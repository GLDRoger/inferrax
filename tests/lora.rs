use inferrax::cli::{parse_chat_args, parse_serve_args};
use inferrax::scheduler::{Scheduler, SchedulerOptions};
use inferrax::{Checkpoint, LoraAdapter, Server, ServerConfig, greedy_token};
use serde_json::{Map, Value, json};
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32(&mut self, scale: f32) -> f32 {
        let u = (self.next_u32() as f64) / (u32::MAX as f64);
        ((u * 2.0 - 1.0) as f32) * scale
    }
}

fn f32_to_bf16(v: f32) -> u16 {
    (v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16
}
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0f;
    let mant = b & 0x07;
    if exp == 0 {
        sign * (mant as f32) * 2.0f32.powi(-9)
    } else if exp == 15 && mant == 7 {
        0.0
    } else {
        sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
    }
}
fn fp4_e2m1_to_f32(nib: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(nib & 0xf) as usize]
}

struct TensorBuilder {
    header: Map<String, Value>,
    data: Vec<u8>,
}

impl TensorBuilder {
    fn new() -> Self {
        Self {
            header: Map::new(),
            data: Vec::new(),
        }
    }
    fn push_raw(&mut self, name: &str, dtype: &str, shape: &[usize], raw: &[u8]) {
        while !self.data.len().is_multiple_of(8) {
            self.data.push(0);
        }
        let start = self.data.len();
        self.data.extend_from_slice(raw);
        let end = self.data.len();
        self.header.insert(
            name.to_owned(),
            json!({ "dtype": dtype, "shape": shape, "data_offsets": [start, end] }),
        );
    }
    fn push_f32(&mut self, name: &str, shape: &[usize], vals: &[f32]) -> Vec<f32> {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.push_raw(name, "F32", shape, &raw);
        vals.to_vec()
    }
    fn push_bf16(&mut self, name: &str, shape: &[usize], vals: &[f32]) -> Vec<f32> {
        let mut raw = Vec::with_capacity(vals.len() * 2);
        let mut exact = Vec::with_capacity(vals.len());
        for &v in vals {
            let b = f32_to_bf16(v);
            raw.extend_from_slice(&b.to_le_bytes());
            exact.push(bf16_to_f32(b));
        }
        self.push_raw(name, "BF16", shape, &raw);
        exact
    }
    fn push_affine4_g64(
        &mut self,
        base: &str,
        rows: usize,
        cols: usize,
        rng: &mut Rng,
        scale: f32,
    ) -> Vec<f32> {
        assert_eq!(cols % 64, 0);
        let groups = cols / 64;
        let words_per_row = cols / 8;
        let mut w_raw = Vec::with_capacity(rows * words_per_row * 4);
        let mut s_raw = Vec::with_capacity(rows * groups * 2);
        let mut b_raw = Vec::with_capacity(rows * groups * 2);
        let mut exact = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for g in 0..groups {
                let sc_b = f32_to_bf16((rng.next_u32() % 7 + 1) as f32 * scale * 0.08);
                let bi_b = f32_to_bf16(rng.f32(scale * 0.5));
                let sc = bf16_to_f32(sc_b);
                let bi = bf16_to_f32(bi_b);
                s_raw.extend_from_slice(&sc_b.to_le_bytes());
                b_raw.extend_from_slice(&bi_b.to_le_bytes());
                for w in 0..8 {
                    let mut packed = 0u32;
                    for k in 0..8 {
                        let nib = (rng.next_u32() & 0xf) as u8;
                        packed |= u32::from(nib) << (k * 4);
                        exact[r * cols + g * 64 + w * 8 + k] = (nib as f32) * sc + bi;
                    }
                    w_raw.extend_from_slice(&packed.to_le_bytes());
                }
            }
        }
        self.push_raw(&format!("{base}.weight"), "U32", &[rows, words_per_row], &w_raw);
        self.push_raw(&format!("{base}.scales"), "BF16", &[rows, groups], &s_raw);
        self.push_raw(&format!("{base}.biases"), "BF16", &[rows, groups], &b_raw);
        exact
    }
    fn push_experts_nvfp4(
        &mut self,
        base: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
        rng: &mut Rng,
        scale: f32,
    ) -> Vec<Vec<f32>> {
        let groups = cols / 16;
        let words_per_row = cols / 8;
        let mut w_raw = Vec::with_capacity(n_exp * rows * words_per_row * 4);
        let mut s_raw = Vec::with_capacity(n_exp * rows * groups);
        let mut s2_raw = Vec::with_capacity(n_exp * 4);
        let mut exact = vec![vec![0.0f32; rows * cols]; n_exp];
        for e in 0..n_exp {
            let s2 = scale * (0.6 + 0.15 * (e as f32));
            s2_raw.extend_from_slice(&s2.to_le_bytes());
            for r in 0..rows {
                for g in 0..groups {
                    let sb = 0x20u8 + ((rng.next_u32() % 24) as u8);
                    let sf = fp8_e4m3_to_f32(sb);
                    s_raw.push(sb);
                    for w in 0..2 {
                        let mut packed = 0u32;
                        for k in 0..8 {
                            let nib = (rng.next_u32() & 0xf) as u8;
                            packed |= u32::from(nib) << (k * 4);
                            exact[e][r * cols + g * 16 + w * 8 + k] = fp4_e2m1_to_f32(nib) * sf * s2;
                        }
                        w_raw.extend_from_slice(&packed.to_le_bytes());
                    }
                }
            }
        }
        self.push_raw(&format!("{base}.weight"), "U32", &[n_exp, rows, words_per_row], &w_raw);
        self.push_raw(&format!("{base}.scales"), "U8", &[n_exp, rows, groups], &s_raw);
        self.push_raw(&format!("{base}.weight_scale_2"), "F32", &[n_exp], &s2_raw);
        exact
    }
    fn push_experts_mxfp8(
        &mut self,
        base: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
        rng: &mut Rng,
    ) -> Vec<Vec<f32>> {
        let groups = cols / 32;
        let words_per_row = cols / 4;
        let mut w_raw = Vec::with_capacity(n_exp * rows * words_per_row * 4);
        let mut s_raw = Vec::with_capacity(n_exp * rows * groups);
        let mut exact = vec![vec![0.0f32; rows * cols]; n_exp];
        for e in 0..n_exp {
            for r in 0..rows {
                for g in 0..groups {
                    let sb = 122u8 + ((rng.next_u32() % 4) as u8);
                    let sf = 2.0f32.powi((sb as i32) - 127);
                    s_raw.push(sb);
                    for w in 0..8 {
                        let mut bytes = [0u8; 4];
                        for k in 0..4 {
                            let sign = ((rng.next_u32() & 1) as u8) << 7;
                            let mag = 0x18u8 + ((rng.next_u32() % 32) as u8);
                            let b = sign | mag;
                            bytes[k] = b;
                            exact[e][r * cols + g * 32 + w * 4 + k] = fp8_e4m3_to_f32(b) * sf;
                        }
                        w_raw.extend_from_slice(&bytes);
                    }
                }
            }
        }
        self.push_raw(&format!("{base}.weight"), "U32", &[n_exp, rows, words_per_row], &w_raw);
        self.push_raw(&format!("{base}.scales"), "U8", &[n_exp, rows, groups], &s_raw);
        exact
    }
    fn push_experts_affine4_g64(
        &mut self,
        base: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
        rng: &mut Rng,
        scale: f32,
    ) -> Vec<Vec<f32>> {
        let groups = cols / 64;
        let words_per_row = cols / 8;
        let mut w_raw = Vec::with_capacity(n_exp * rows * words_per_row * 4);
        let mut s_raw = Vec::with_capacity(n_exp * rows * groups * 2);
        let mut b_raw = Vec::with_capacity(n_exp * rows * groups * 2);
        let mut exact = vec![vec![0.0f32; rows * cols]; n_exp];
        for e in 0..n_exp {
            for r in 0..rows {
                for g in 0..groups {
                    let sc_b = f32_to_bf16((rng.next_u32() % 5 + 1) as f32 * scale * 0.06);
                    let bi_b = f32_to_bf16(rng.f32(scale * 0.35));
                    let sc = bf16_to_f32(sc_b);
                    let bi = bf16_to_f32(bi_b);
                    s_raw.extend_from_slice(&sc_b.to_le_bytes());
                    b_raw.extend_from_slice(&bi_b.to_le_bytes());
                    for w in 0..8 {
                        let mut packed = 0u32;
                        for k in 0..8 {
                            let nib = (rng.next_u32() & 0xf) as u8;
                            packed |= u32::from(nib) << (k * 4);
                            exact[e][r * cols + g * 64 + w * 8 + k] = (nib as f32) * sc + bi;
                        }
                        w_raw.extend_from_slice(&packed.to_le_bytes());
                    }
                }
            }
        }
        self.push_raw(&format!("{base}.weight"), "U32", &[n_exp, rows, words_per_row], &w_raw);
        self.push_raw(&format!("{base}.scales"), "BF16", &[n_exp, rows, groups], &s_raw);
        self.push_raw(&format!("{base}.biases"), "BF16", &[n_exp, rows, groups], &b_raw);
        exact
    }
    fn write_to(&self, path: &Path) {
        let mut hdr = Value::Object(self.header.clone()).to_string();
        while !hdr.len().is_multiple_of(8) {
            hdr.push(' ');
        }
        let mut out = hdr.len().to_le_bytes().to_vec();
        out.extend_from_slice(hdr.as_bytes());
        out.extend_from_slice(&self.data);
        fs::write(path, out).unwrap();
    }
}

struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inferrax-lora-{tag}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

// ---------------------------------------------------------------------------
// Independent CPU oracle for Inkling-2 with BF16 dense & 3D MoE LoRA deltas
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct DenseLoraRef {
    rank: usize,
    scale: f32,
    a: Vec<f32>, // [rank, in_dim] BF16-quantized
    b: Vec<f32>, // [out_dim, rank] BF16-quantized
}

impl DenseLoraRef {
    fn add_to(&self, x: &[f32], y: &mut [f32]) {
        let in_dim = x.len();
        let out_dim = y.len();
        let mut h = vec![0.0f64; self.rank];
        for r in 0..self.rank {
            let mut acc = 0.0f64;
            for c in 0..in_dim {
                acc += (self.a[r * in_dim + c] as f64) * (x[c] as f64);
            }
            h[r] = acc;
        }
        for o in 0..out_dim {
            let mut acc = 0.0f64;
            for r in 0..self.rank {
                acc += (self.b[o * self.rank + r] as f64) * h[r];
            }
            y[o] += (acc as f32) * self.scale;
        }
    }
}

#[derive(Clone)]
struct MoeLoraRef {
    rank: usize,
    experts_a: usize,
    experts_b: usize,
    scale: f32,
    a: Vec<f32>, // [ea, rank, in_dim]
    b: Vec<f32>, // [eb, out_dim, rank]
}

impl MoeLoraRef {
    fn add_expert(&self, expert: usize, x: &[f32], y: &mut [f32]) {
        let in_dim = x.len();
        let out_dim = y.len();
        let ea = if self.experts_a == 1 { 0 } else { expert };
        let eb = if self.experts_b == 1 { 0 } else { expert };
        let a_base = ea * self.rank * in_dim;
        let b_base = eb * out_dim * self.rank;
        let mut h = vec![0.0f64; self.rank];
        for r in 0..self.rank {
            let mut acc = 0.0f64;
            for c in 0..in_dim {
                acc += (self.a[a_base + r * in_dim + c] as f64) * (x[c] as f64);
            }
            h[r] = acc;
        }
        for o in 0..out_dim {
            let mut acc = 0.0f64;
            for r in 0..self.rank {
                acc += (self.b[b_base + o * self.rank + r] as f64) * h[r];
            }
            y[o] += (acc as f32) * self.scale;
        }
    }
}

fn matvec(w: &[f32], rows: usize, cols: usize, x: &[f32], lora: Option<&DenseLoraRef>) -> Vec<f32> {
    let mut y = vec![0.0f32; rows];
    for r in 0..rows {
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += (w[r * cols + c] as f64) * (x[c] as f64);
        }
        y[r] = acc as f32;
    }
    if let Some(l) = lora {
        l.add_to(x, &mut y);
    }
    y
}

fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let ms: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (x.len() as f64);
    let inv = (ms + eps as f64).sqrt().recip() as f32;
    x.iter()
        .enumerate()
        .map(|(i, &v)| v * inv * w.map_or(1.0, |g| g[i]))
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softcap(x: f32, cap: f32) -> f32 {
    cap * (x / cap).tanh()
}

fn l2_clip_scale_heads(
    x: &mut [f32],
    n_heads: usize,
    hd: usize,
    clip: f32,
    scale: Option<&[f32]>,
    log_mult: f32,
) {
    for h in 0..n_heads {
        let sl = &mut x[h * hd..(h + 1) * hd];
        let norm = sl.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt() as f32;
        let c = if norm > clip { clip / norm } else { 1.0 };
        for d in 0..hd {
            let s = scale.map_or(1.0, |sc| sc[h * hd + d]);
            sl[d] = sl[d] * s * c * log_mult;
        }
    }
}

fn attn_res_mix(
    blocks: &[Vec<f32>],
    partial: Option<&[f32]>,
    queries: &[Vec<f32>],
    eps: f32,
    normalize_values: bool,
    pre_normalized: bool,
) -> Vec<Vec<f32>> {
    let mut states: Vec<&[f32]> = blocks.iter().map(|b| b.as_slice()).collect();
    if let Some(p) = partial {
        states.push(p);
    }
    let dim = states[0].len();
    let keys: Vec<Vec<f32>> = states
        .iter()
        .map(|s| if pre_normalized { s.to_vec() } else { rms_norm(s, None, eps) })
        .collect();
    let inv_sqrt = (dim as f32).sqrt().recip();
    let mut outs = Vec::with_capacity(queries.len());
    for q in queries {
        let logits: Vec<f32> = keys
            .iter()
            .map(|k| {
                q.iter()
                    .zip(k)
                    .map(|(&a, &b)| (a as f64) * (b as f64))
                    .sum::<f64>() as f32
                    * inv_sqrt
            })
            .collect();
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
        let denom: f32 = exps.iter().sum();
        let mut out = vec![0.0f32; dim];
        for s in 0..states.len() {
            let w = exps[s] / denom;
            let src: &[f32] = if normalize_values { &keys[s] } else { states[s] };
            for d in 0..dim {
                out[d] += w * src[d];
            }
        }
        outs.push(out);
    }
    outs
}

fn static_conv_step(
    x: &[f32],
    w: &[f32],
    st: &mut [[f32; 64]; 3],
    inv_s: f32,
    resid: Option<&[f32]>,
) -> Vec<f32> {
    let c = x.len();
    let mut y = vec![0.0f32; c];
    for i in 0..c {
        let v = (w[i * 4] * st[0][i]
            + w[i * 4 + 1] * st[1][i]
            + w[i * 4 + 2] * st[2][i]
            + w[i * 4 + 3] * x[i]
            + x[i])
            * inv_s
            + resid.map_or(0.0, |r| r[i]);
        y[i] = v;
        st[0][i] = st[1][i];
        st[1][i] = st[2][i];
        st[2][i] = x[i];
    }
    y
}

fn static_conv_step_32(x: &[f32], w: &[f32], st: &mut [[f32; 32]; 3], inv_s: f32) -> Vec<f32> {
    let c = x.len();
    let mut y = vec![0.0f32; c];
    for i in 0..c {
        y[i] = (w[i * 4] * st[0][i]
            + w[i * 4 + 1] * st[1][i]
            + w[i * 4 + 2] * st[2][i]
            + w[i * 4 + 3] * x[i]
            + x[i])
            * inv_s;
        st[0][i] = st[1][i];
        st[1][i] = st[2][i];
        st[2][i] = x[i];
    }
    y
}

fn dyn_conv_step_32(
    x: &[f32],
    sw: &[f32],
    dw: &[f32],
    nk: usize,
    hd: usize,
    st: &mut [[f32; 32]; 3],
    inv_s: f32,
) -> Vec<f32> {
    let c = nk * hd;
    let mut y = vec![0.0f32; c];
    for i in 0..c {
        let h = i / hd;
        let v = (x[i] * (sw[i] + dw[h * 4])
            + st[2][i] * (sw[c + i] + dw[h * 4 + 1])
            + st[1][i] * (sw[2 * c + i] + dw[h * 4 + 2])
            + st[0][i] * (sw[3 * c + i] + dw[h * 4 + 3])
            + x[i])
            * inv_s;
        y[i] = v;
        st[0][i] = st[1][i];
        st[1][i] = st[2][i];
        st[2][i] = x[i];
    }
    y
}

#[derive(Clone)]
struct OracleController {
    down: Vec<f32>,
    forget: Vec<f32>,
    gain: Vec<f32>,
    rank: usize,
    down_lora: Option<DenseLoraRef>,
    forget_lora: Option<DenseLoraRef>,
    gain_lora: Option<DenseLoraRef>,
}

impl OracleController {
    fn apply(&self, x: &[f32], msg: &[f32], eps: f32) -> Vec<f32> {
        let h = x.len();
        let xn = rms_norm(x, None, eps);
        let mn = rms_norm(msg, None, eps);
        let mut pair = Vec::with_capacity(2 * h);
        pair.extend_from_slice(&xn);
        pair.extend_from_slice(&mn);
        let z = matvec(&self.down, self.rank, 2 * h, &pair, self.down_lora.as_ref());
        let fg = matvec(&self.forget, h, self.rank, &z, self.forget_lora.as_ref());
        let gn = matvec(&self.gain, h, self.rank, &z, self.gain_lora.as_ref());
        (0..h)
            .map(|i| (1.0 - fg[i].tanh()) * x[i] + gn[i].tanh() * msg[i])
            .collect()
    }
}

struct OracleLayer {
    is_sliding: bool,
    attn_res_q: Option<Vec<Vec<f32>>>,
    mlp_res_q: Vec<f32>,
    input_norm: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    v_norm: Option<Vec<f32>>,
    post_attn_norm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    r_proj: Vec<f32>,
    o_proj: Vec<f32>,
    gate_proj: Vec<f32>,
    sink_proj: Vec<f32>,
    q_lora: Option<DenseLoraRef>,
    k_lora: Option<DenseLoraRef>,
    v_lora: Option<DenseLoraRef>,
    r_lora: Option<DenseLoraRef>,
    o_lora: Option<DenseLoraRef>,
    gate_lora: Option<DenseLoraRef>,
    sink_lora: Option<DenseLoraRef>,
    q_scale: Vec<f32>,
    rel_scale: Vec<f32>,
    rel_proj: Vec<f32>,
    k_sconv_static: Vec<f32>,
    v_sconv_static: Vec<f32>,
    k_sconv_proj: Option<Vec<f32>>,
    v_sconv_proj: Option<Vec<f32>>,
    k_sconv_lora: Option<DenseLoraRef>,
    v_sconv_lora: Option<DenseLoraRef>,
    attn_sconv: Vec<f32>,
    mlp_sconv: Vec<f32>,
    router_w: Vec<f32>,
    router_lora: Option<DenseLoraRef>,
    router_bias: Vec<f32>,
    gate_exp: Vec<Vec<f32>>,
    up_exp: Vec<Vec<f32>>,
    down_exp: Vec<Vec<f32>>,
    moe_w1_lora: Option<MoeLoraRef>,
    moe_w3_lora: Option<MoeLoraRef>,
    moe_w2_lora: Option<MoeLoraRef>,
    controllers: Option<[OracleController; 4]>,
}

struct OracleVisit {
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    k_conv_st: [[f32; 32]; 3],
    v_conv_st: [[f32; 32]; 3],
    attn_conv_st: [[f32; 64]; 3],
    mlp_conv_st: [[f32; 64]; 3],
}

impl OracleVisit {
    fn new() -> Self {
        Self {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            k_conv_st: [[0.0; 32]; 3],
            v_conv_st: [[0.0; 32]; 3],
            attn_conv_st: [[0.0; 64]; 3],
            mlp_conv_st: [[0.0; 64]; 3],
        }
    }
}

struct OracleModel {
    hidden: usize,
    inter: usize,
    vocab: usize,
    unpadded_vocab: usize,
    nq: usize,
    nk: usize,
    hd: usize,
    d_rel: usize,
    rel_extent: usize,
    sliding: usize,
    eps: f32,
    qk_clip: f32,
    rel_clip: f32,
    log_floor: f32,
    log_alpha: f32,
    layers_per_block: usize,
    n_experts: usize,
    top_k: usize,
    route_scale: f32,
    gate_softcap: f32,
    up_softcap: f32,
    final_softcap: f32,
    loop_cfg: Option<(usize, usize, usize)>,
    layer_indices: Vec<usize>,
    embed: Vec<f32>,
    embed_norm: Vec<f32>,
    final_res_q: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    head_lora: Option<DenseLoraRef>,
    message_queries: Vec<Vec<Vec<f32>>>,
    layers: Vec<OracleLayer>,
    visits: Vec<OracleVisit>,
}

impl OracleModel {
    fn step_token(&mut self, tok: u32, pos: usize) -> Vec<f32> {
        let h = self.hidden;
        let inv_s5 = 5.0f32.sqrt().recip();
        let inv_s9 = 1.0f32 / 3.0f32;
        let emb_row = &self.embed[(tok as usize) * h..(tok as usize + 1) * h];
        let mut x_cur = rms_norm(emb_row, Some(&self.embed_norm), self.eps);
        let mut blocks: Vec<Vec<f32>> = Vec::new();
        let mut prelude_x = Vec::new();
        let mut prelude_blocks = 0usize;
        let mut bank: Vec<Vec<f32>> = Vec::new();

        for vi in 0..self.layer_indices.len() {
            let li = self.layer_indices[vi];
            let layer = &self.layers[li];
            let vc = &mut self.visits[vi];

            if let Some((cs, _, _)) = self.loop_cfg {
                if li == cs {
                    if vi == li {
                        prelude_x = x_cur.clone();
                        prelude_blocks = blocks.len();
                    } else {
                        bank.clear();
                        for sb in (prelude_blocks + 1)..blocks.len() {
                            bank.push(rms_norm(&blocks[sb], None, self.eps));
                        }
                        bank.push(rms_norm(&x_cur, None, self.eps));
                        x_cur = prelude_x.clone();
                        blocks.truncate(prelude_blocks);
                    }
                }
            }
            let in_core = self.loop_cfg.is_some_and(|(cs, ce, _)| li >= cs && li < ce);
            let messages: Option<Vec<Vec<f32>>> = if in_core && !bank.is_empty() {
                let core_pos = li - self.loop_cfg.unwrap().0;
                let qs = &self.message_queries[core_pos];
                Some(attn_res_mix(&bank, None, qs, self.eps, false, true))
            } else {
                None
            };

            let mixed: Vec<Vec<f32>> = if let Some(qs) = &layer.attn_res_q {
                attn_res_mix(&blocks, Some(&x_cur), qs, self.eps, true, false)
            } else {
                vec![x_cur.clone()]
            };
            let part_src = |p: usize| -> &[f32] { &mixed[p.min(mixed.len() - 1)] };

            let (q_in, k_in, v_in) = if layer.is_sliding {
                let norm_w = layer.input_norm.as_deref().unwrap();
                if let Some(msgs) = &messages {
                    let ctrls = layer.controllers.as_ref().unwrap();
                    let qa = rms_norm(
                        &ctrls[0].apply(part_src(0), &msgs[0], self.eps),
                        Some(norm_w),
                        self.eps,
                    );
                    let ka = rms_norm(
                        &ctrls[1].apply(part_src(1), &msgs[1], self.eps),
                        Some(norm_w),
                        self.eps,
                    );
                    let va = rms_norm(
                        &ctrls[2].apply(part_src(2), &msgs[2], self.eps),
                        Some(norm_w),
                        self.eps,
                    );
                    (qa, ka, va)
                } else {
                    let n = rms_norm(part_src(0), Some(norm_w), self.eps);
                    (n.clone(), n.clone(), n)
                }
            } else {
                let (mut qa, mut ka, mut va) = (
                    part_src(0).to_vec(),
                    part_src(1).to_vec(),
                    part_src(2).to_vec(),
                );
                if let Some(msgs) = &messages {
                    let ctrls = layer.controllers.as_ref().unwrap();
                    qa = ctrls[0].apply(&qa, &msgs[0], self.eps);
                    ka = ctrls[1].apply(&ka, &msgs[1], self.eps);
                    va = ctrls[2].apply(&va, &msgs[2], self.eps);
                }
                (
                    rms_norm(&qa, layer.q_norm.as_deref(), self.eps),
                    rms_norm(&ka, layer.k_norm.as_deref(), self.eps),
                    rms_norm(&va, layer.v_norm.as_deref(), self.eps),
                )
            };

            let mut q = matvec(&layer.q_proj, self.nq * self.hd, h, &q_in, layer.q_lora.as_ref());
            let k_raw = matvec(&layer.k_proj, self.nk * self.hd, h, &k_in, layer.k_lora.as_ref());
            let v_raw = matvec(&layer.v_proj, self.nk * self.hd, h, &v_in, layer.v_lora.as_ref());
            let mut r = matvec(&layer.r_proj, self.nq * self.d_rel, h, &q_in, layer.r_lora.as_ref());
            let gate = matvec(&layer.gate_proj, self.nq * self.hd, h, &q_in, layer.gate_lora.as_ref());
            let sinks = matvec(&layer.sink_proj, self.nq, h, &q_in, layer.sink_lora.as_ref());

            let mut k = if layer.is_sliding {
                static_conv_step_32(&k_raw, &layer.k_sconv_static, &mut vc.k_conv_st, inv_s5)
            } else {
                let dw = matvec(
                    layer.k_sconv_proj.as_ref().unwrap(),
                    self.nk * 4,
                    h,
                    &k_in,
                    layer.k_sconv_lora.as_ref(),
                );
                dyn_conv_step_32(&k_raw, &layer.k_sconv_static, &dw, self.nk, self.hd, &mut vc.k_conv_st, inv_s9)
            };
            let mut v = if layer.is_sliding {
                static_conv_step_32(&v_raw, &layer.v_sconv_static, &mut vc.v_conv_st, inv_s5)
            } else {
                let dw = matvec(
                    layer.v_sconv_proj.as_ref().unwrap(),
                    self.nk * 4,
                    h,
                    &v_in,
                    layer.v_sconv_lora.as_ref(),
                );
                dyn_conv_step_32(&v_raw, &layer.v_sconv_static, &dw, self.nk, self.hd, &mut vc.v_conv_st, inv_s9)
            };

            let log_mult = if !layer.is_sliding && self.log_floor > 0.0 {
                let ratio = (pos as f32 + 1.0) / self.log_floor;
                if ratio > 1.0 {
                    1.0 + self.log_alpha * ratio.ln()
                } else {
                    1.0
                }
            } else {
                1.0
            };

            l2_clip_scale_heads(&mut q, self.nq, self.hd, self.qk_clip, Some(&layer.q_scale), log_mult);
            l2_clip_scale_heads(&mut k, self.nk, self.hd, self.qk_clip, None, 1.0);
            l2_clip_scale_heads(&mut r, self.nq, self.d_rel, self.rel_clip, Some(&layer.rel_scale), log_mult);
            for kh in 0..self.nk {
                let sl = &mut v[kh * self.hd..(kh + 1) * self.hd];
                let vn = rms_norm(sl, None, self.eps);
                sl.copy_from_slice(&vn);
            }
            vc.k_cache.push(k);
            vc.v_cache.push(v);

            let k_start = if layer.is_sliding && pos + 1 > self.sliding {
                pos + 1 - self.sliding
            } else {
                0
            };
            let rel_ext = if layer.is_sliding {
                self.sliding
            } else {
                self.rel_extent
            };
            let scale = (self.hd as f32).sqrt().recip();
            let mut attn_out = vec![0.0f32; self.nq * self.hd];
            for head in 0..self.nq {
                let kh = head / (self.nq / self.nk);
                let qh = &q[head * self.hd..(head + 1) * self.hd];
                let rh = &r[head * self.d_rel..(head + 1) * self.d_rel];
                let mut scores = Vec::with_capacity(pos + 1 - k_start + 1);
                for kp in k_start..=pos {
                    let kk = &vc.k_cache[kp][kh * self.hd..(kh + 1) * self.hd];
                    let mut sc = qh
                        .iter()
                        .zip(kk)
                        .map(|(&a, &b)| (a as f64) * (b as f64))
                        .sum::<f64>() as f32
                        * scale;
                    let dist = pos - kp;
                    if dist < rel_ext {
                        let mut rb = 0.0f64;
                        for d in 0..self.d_rel {
                            rb += (rh[d] as f64) * (layer.rel_proj[d * rel_ext + dist] as f64);
                        }
                        sc += rb as f32;
                    }
                    scores.push(sc);
                }
                let sink_s = sinks[head];
                let mx = scores.iter().copied().fold(sink_s, f32::max);
                let mut denom = (sink_s - mx).exp();
                let mut acc = vec![0.0f32; self.hd];
                for (idx, kp) in (k_start..=pos).enumerate() {
                    let w = (scores[idx] - mx).exp();
                    denom += w;
                    let vv = &vc.v_cache[kp][kh * self.hd..(kh + 1) * self.hd];
                    for d in 0..self.hd {
                        acc[d] += w * vv[d];
                    }
                }
                for d in 0..self.hd {
                    let g = sigmoid(gate[head * self.hd + d]);
                    attn_out[head * self.hd + d] = (acc[d] / denom) * g;
                }
            }
            let o_proj_out = matvec(&layer.o_proj, h, self.nq * self.hd, &attn_out, layer.o_lora.as_ref());
            let is_block_boundary = (li % self.layers_per_block) == 0;
            let resid = static_conv_step(
                &o_proj_out,
                &layer.attn_sconv,
                &mut vc.attn_conv_st,
                inv_s5,
                if is_block_boundary { None } else { Some(&x_cur) },
            );
            if is_block_boundary {
                blocks.push(x_cur.clone());
            }

            let mut mlp_in = attn_res_mix(
                &blocks,
                Some(&resid),
                std::slice::from_ref(&layer.mlp_res_q),
                self.eps,
                true,
                false,
            )
            .pop()
            .unwrap();
            if let Some(msgs) = &messages {
                let ctrls = layer.controllers.as_ref().unwrap();
                mlp_in = ctrls[3].apply(&mlp_in, &msgs[3], self.eps);
            }
            let mlp_norm = rms_norm(&mlp_in, Some(&layer.post_attn_norm), self.eps);

            let r_logits = matvec(&layer.router_w, self.n_experts, h, &mlp_norm, layer.router_lora.as_ref());
            let scores: Vec<f32> = r_logits.iter().map(|&v| sigmoid(v)).collect();
            let mut idx_bias: Vec<(usize, f32)> = scores
                .iter()
                .enumerate()
                .map(|(e, &s)| (e, s + layer.router_bias[e]))
                .collect();
            idx_bias.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let top = &idx_bias[..self.top_k];
            let w_sum: f32 = top.iter().map(|&(e, _)| scores[e]).sum();
            let mut moe_out = vec![0.0f32; h];
            for &(e, _) in top {
                let wt = (scores[e] / (w_sum + 1e-20)) * self.route_scale;
                let mut g = matvec(&layer.gate_exp[e], self.inter, h, &mlp_norm, None);
                if let Some(m1) = &layer.moe_w1_lora {
                    m1.add_expert(e, &mlp_norm, &mut g);
                }
                let mut u = matvec(&layer.up_exp[e], self.inter, h, &mlp_norm, None);
                if let Some(m3) = &layer.moe_w3_lora {
                    m3.add_expert(e, &mlp_norm, &mut u);
                }
                let mut act = vec![0.0f32; self.inter];
                for j in 0..self.inter {
                    let gc = softcap(g[j], self.gate_softcap);
                    let uc = softcap(u[j], self.up_softcap);
                    act[j] = (gc * sigmoid(gc)) * uc;
                }
                let mut d_out = matvec(&layer.down_exp[e], h, self.inter, &act, None);
                if let Some(m2) = &layer.moe_w2_lora {
                    m2.add_expert(e, &act, &mut d_out);
                }
                for j in 0..h {
                    moe_out[j] += wt * d_out[j];
                }
            }
            x_cur = static_conv_step(
                &moe_out,
                &layer.mlp_sconv,
                &mut vc.mlp_conv_st,
                inv_s5,
                Some(&resid),
            );
        }

        let final_mix = attn_res_mix(
            &blocks,
            Some(&x_cur),
            std::slice::from_ref(&self.final_res_q),
            self.eps,
            true,
            false,
        )
        .pop()
        .unwrap();
        let norm_h = rms_norm(&final_mix, Some(&self.final_norm), self.eps);
        let mut logits = matvec(&self.lm_head, self.vocab, h, &norm_h, self.head_lora.as_ref());
        if self.final_softcap > 0.0 {
            for v in &mut logits {
                *v = softcap(*v, self.final_softcap);
            }
        }
        logits.truncate(self.unpadded_vocab);
        logits
    }
}

fn push_dense_lora(
    lb: &mut TensorBuilder,
    rng: &mut Rng,
    key: &str,
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    scale: f32,
    amp: f32,
) -> DenseLoraRef {
    let a = lb.push_bf16(
        &format!("{key}.lora_A.weight"),
        &[rank, in_dim],
        &(0..rank * in_dim).map(|_| rng.f32(amp)).collect::<Vec<_>>(),
    );
    let b = lb.push_bf16(
        &format!("{key}.lora_B.weight"),
        &[out_dim, rank],
        &(0..out_dim * rank).map(|_| rng.f32(amp)).collect::<Vec<_>>(),
    );
    DenseLoraRef { rank, scale, a, b }
}

#[allow(clippy::too_many_arguments)]
fn push_moe_lora(
    lb: &mut TensorBuilder,
    rng: &mut Rng,
    key: &str,
    ea: usize,
    eb: usize,
    out_dim: usize,
    in_dim: usize,
    rank: usize,
    scale: f32,
    amp: f32,
) -> MoeLoraRef {
    let a = lb.push_bf16(
        &format!("{key}.lora_A.weight"),
        &[ea, rank, in_dim],
        &(0..ea * rank * in_dim)
            .map(|_| rng.f32(amp))
            .collect::<Vec<_>>(),
    );
    let b = lb.push_bf16(
        &format!("{key}.lora_B.weight"),
        &[eb, out_dim, rank],
        &(0..eb * out_dim * rank)
            .map(|_| rng.f32(amp))
            .collect::<Vec<_>>(),
    );
    MoeLoraRef {
        rank,
        experts_a: ea,
        experts_b: eb,
        scale,
        a,
        b,
    }
}

fn build_inkling2_with_lora(
    looped: bool,
    seed: u64,
    use_rslora: bool,
) -> (TempDir, TempDir, OracleModel) {
    let model_dir = TempDir::new(if looped { "ink2-loop" } else { "ink2-flat" });
    let lora_dir = TempDir::new(if looped { "adp-loop" } else { "adp-flat" });
    let mut rng = Rng(seed);
    let mut tb = TensorBuilder::new();
    let mut lb = TensorBuilder::new();
    let mut qcfg = Map::new();
    qcfg.insert("group_size".into(), json!(64));
    qcfg.insert("bits".into(), json!(4));
    qcfg.insert("mode".into(), json!("affine"));

    let hidden = 64;
    let inter = 64;
    let vocab = 32;
    let unpadded_vocab = 24;
    let n_layers = 4;
    let nq = 4;
    let nk = 2;
    let hd = 16;
    let d_rel = 16;
    let sliding = 4;
    let rel_extent = 8;
    let n_experts = 4;
    let top_k = 2;
    let gate_rank = 16;
    let eps = 1e-6f32;
    let layers_per_block = 2;
    let local_ids: Vec<usize> = vec![0, 1];
    let loop_cfg = if looped { Some((1usize, 3usize, 2usize)) } else { None };
    let layer_indices = if let Some((cs, ce, np)) = loop_cfg {
        let mut v = Vec::new();
        v.extend(0..cs);
        for _ in 0..np {
            v.extend(cs..ce);
        }
        v.extend(ce..n_layers);
        v
    } else {
        (0..n_layers).collect()
    };

    let rank = 4usize;
    let alpha = 8.0f32;
    let default_scale = if use_rslora {
        alpha / (rank as f32).sqrt()
    } else {
        alpha / (rank as f32)
    };
    let head_alpha = 4.0f32;
    let head_scale = if use_rslora {
        head_alpha / (rank as f32).sqrt()
    } else {
        head_alpha / (rank as f32)
    };

    let prefix = "language_model.model";
    let embed = tb.push_affine4_g64(&format!("{prefix}.embed_tokens"), vocab, hidden, &mut rng, 0.8);
    let embed_norm = tb.push_bf16(
        &format!("{prefix}.embed_norm.weight"),
        &[hidden],
        &(0..hidden).map(|_| 0.8 + rng.f32(0.2)).collect::<Vec<_>>(),
    );
    let final_res_q = tb.push_f32(
        &format!("{prefix}.final_input.query"),
        &[hidden],
        &(0..hidden).map(|_| rng.f32(0.4)).collect::<Vec<_>>(),
    );
    let final_norm = tb.push_bf16(
        &format!("{prefix}.norm.weight"),
        &[hidden],
        &(0..hidden).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>(),
    );
    let lm_head = tb.push_affine4_g64("language_model.lm_head", vocab, hidden, &mut rng, 0.5);
    let head_lora = Some(push_dense_lora(
        &mut lb,
        &mut rng,
        "base_model.model.language_model.lm_head",
        vocab,
        hidden,
        rank,
        head_scale,
        0.25,
    ));

    let mut message_queries = Vec::new();
    if let Some((cs, ce, _)) = loop_cfg {
        let core_len = ce - cs;
        let flat: Vec<f32> = (0..core_len * 4 * hidden).map(|_| rng.f32(0.3)).collect();
        let exact = tb.push_f32(&format!("{prefix}.message_queries"), &[core_len, 4, hidden], &flat);
        for i in 0..core_len {
            let mut qs = Vec::new();
            for q in 0..4 {
                let off = (i * 4 + q) * hidden;
                qs.push(exact[off..off + hidden].to_vec());
            }
            message_queries.push(qs);
        }
    }

    let mut layers = Vec::with_capacity(n_layers);
    for i in 0..n_layers {
        let lp = format!("{prefix}.layers.{i}");
        let ap = format!("{lp}.self_attn");
        let is_sliding = local_ids.contains(&i);
        let rel_ext = if is_sliding { sliding } else { rel_extent };

        let attn_res_q = if i > 0 {
            if is_sliding {
                let q = tb.push_f32(
                    &format!("{lp}.attention_input.query"),
                    &[hidden],
                    &(0..hidden).map(|_| rng.f32(0.4)).collect::<Vec<_>>(),
                );
                Some(vec![q])
            } else {
                let q = tb.push_f32(
                    &format!("{lp}.attention_input.query"),
                    &[3, hidden],
                    &(0..3 * hidden).map(|_| rng.f32(0.4)).collect::<Vec<_>>(),
                );
                Some(vec![
                    q[..hidden].to_vec(),
                    q[hidden..2 * hidden].to_vec(),
                    q[2 * hidden..].to_vec(),
                ])
            }
        } else {
            None
        };
        let mlp_res_q = tb.push_f32(
            &format!("{lp}.mlp_input.query"),
            &[hidden],
            &(0..hidden).map(|_| rng.f32(0.4)).collect::<Vec<_>>(),
        );
        let (input_norm, q_norm, k_norm, v_norm) = if is_sliding {
            (
                Some(tb.push_bf16(
                    &format!("{lp}.input_layernorm.weight"),
                    &[hidden],
                    &(0..hidden).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>(),
                )),
                None,
                None,
                None,
            )
        } else {
            (
                None,
                Some(tb.push_bf16(
                    &format!("{lp}.q_input_layernorm.weight"),
                    &[hidden],
                    &(0..hidden).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>(),
                )),
                Some(tb.push_bf16(
                    &format!("{lp}.k_input_layernorm.weight"),
                    &[hidden],
                    &(0..hidden).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>(),
                )),
                Some(tb.push_bf16(
                    &format!("{lp}.v_input_layernorm.weight"),
                    &[hidden],
                    &(0..hidden).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>(),
                )),
            )
        };
        let post_attn_norm = tb.push_bf16(
            &format!("{lp}.post_attention_layernorm.weight"),
            &[hidden],
            &(0..hidden).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>(),
        );

        let q_proj = tb.push_affine4_g64(&format!("{ap}.q_proj"), nq * hd, hidden, &mut rng, 0.3);
        let k_proj = tb.push_affine4_g64(&format!("{ap}.k_proj"), nk * hd, hidden, &mut rng, 0.3);
        let v_proj = tb.push_affine4_g64(&format!("{ap}.v_proj"), nk * hd, hidden, &mut rng, 0.3);
        let r_proj = tb.push_affine4_g64(&format!("{ap}.r_proj"), nq * d_rel, hidden, &mut rng, 0.3);
        let o_proj = tb.push_affine4_g64(&format!("{ap}.o_proj"), hidden, nq * hd, &mut rng, 0.3);
        let gate_proj = tb.push_affine4_g64(&format!("{ap}.gate_proj"), nq * hd, hidden, &mut rng, 0.3);
        let sink_proj = tb.push_affine4_g64(&format!("{ap}.sink_proj"), nq, hidden, &mut rng, 0.3);

        let q_scale = tb.push_bf16(
            &format!("{ap}.q_scale"),
            &[nq, hd],
            &(0..nq * hd).map(|_| 0.9 + rng.f32(0.2)).collect::<Vec<_>>(),
        );
        let rel_scale = tb.push_bf16(
            &format!("{ap}.rel_scale"),
            &[nq, d_rel],
            &(0..nq * d_rel).map(|_| 0.5 + rng.f32(0.2)).collect::<Vec<_>>(),
        );
        let rel_proj = tb.push_bf16(
            &format!("{ap}.rel_proj"),
            &[d_rel, rel_ext],
            &(0..d_rel * rel_ext).map(|_| rng.f32(0.2)).collect::<Vec<_>>(),
        );

        let (k_sconv_static, v_sconv_static, k_sconv_proj, v_sconv_proj) = if is_sliding {
            (
                tb.push_bf16(
                    &format!("{ap}.k_sconv.conv.weight"),
                    &[nk * hd, 4, 1],
                    &(0..nk * hd * 4).map(|_| rng.f32(0.3)).collect::<Vec<_>>(),
                ),
                tb.push_bf16(
                    &format!("{ap}.v_sconv.conv.weight"),
                    &[nk * hd, 4, 1],
                    &(0..nk * hd * 4).map(|_| rng.f32(0.3)).collect::<Vec<_>>(),
                ),
                None,
                None,
            )
        } else {
            (
                tb.push_bf16(
                    &format!("{ap}.k_sconv.static_weight"),
                    &[4, nk * hd],
                    &(0..4 * nk * hd).map(|_| rng.f32(0.3)).collect::<Vec<_>>(),
                ),
                tb.push_bf16(
                    &format!("{ap}.v_sconv.static_weight"),
                    &[4, nk * hd],
                    &(0..4 * nk * hd).map(|_| rng.f32(0.3)).collect::<Vec<_>>(),
                ),
                Some(tb.push_affine4_g64(
                    &format!("{ap}.k_sconv.weight_proj"),
                    nk * 4,
                    hidden,
                    &mut rng,
                    0.2,
                )),
                Some(tb.push_affine4_g64(
                    &format!("{ap}.v_sconv.weight_proj"),
                    nk * 4,
                    hidden,
                    &mut rng,
                    0.2,
                )),
            )
        };
        let attn_sconv = tb.push_bf16(
            &format!("{lp}.attn_sconv.conv.weight"),
            &[hidden, 4, 1],
            &(0..hidden * 4).map(|_| rng.f32(0.3)).collect::<Vec<_>>(),
        );
        let mlp_sconv = tb.push_bf16(
            &format!("{lp}.mlp_sconv.conv.weight"),
            &[hidden, 4, 1],
            &(0..hidden * 4).map(|_| rng.f32(0.3)).collect::<Vec<_>>(),
        );

        let router_w = tb.push_bf16(
            &format!("{lp}.mlp.gate_weight"),
            &[n_experts, hidden],
            &(0..n_experts * hidden).map(|_| rng.f32(0.4)).collect::<Vec<_>>(),
        );
        let router_bias = tb.push_f32(
            &format!("{lp}.mlp.e_score_correction_bias"),
            &[n_experts],
            &(0..n_experts).map(|_| rng.f32(0.1)).collect::<Vec<_>>(),
        );

        // Attach dense LoRA across attention, dyn conv, router, and controllers on selected layers
        // so both LoRA-enabled AND base-fast-path layers execute in the same forward pass.
        let lora_lp = format!("base_model.model.layers.{i}");
        let lora_ap = format!("{lora_lp}.self_attn");
        let q_lora = Some(push_dense_lora(&mut lb, &mut rng, &format!("{lora_ap}.q_proj"), nq * hd, hidden, rank, default_scale, 0.25));
        let k_lora = (i % 2 == 0).then(|| push_dense_lora(&mut lb, &mut rng, &format!("{lora_ap}.k_proj"), nk * hd, hidden, rank, default_scale, 0.25));
        let v_lora = (i % 2 == 1).then(|| push_dense_lora(&mut lb, &mut rng, &format!("{lora_ap}.v_proj"), nk * hd, hidden, rank, default_scale, 0.25));
        let r_lora = (i == 0 || i == 2).then(|| push_dense_lora(&mut lb, &mut rng, &format!("{lora_ap}.r_proj"), nq * d_rel, hidden, rank, default_scale, 0.2));
        let o_lora = Some(push_dense_lora(&mut lb, &mut rng, &format!("{lora_ap}.o_proj"), hidden, nq * hd, rank, default_scale, 0.25));
        let gate_lora = (i == 1 || i == 3).then(|| push_dense_lora(&mut lb, &mut rng, &format!("{lora_ap}.gate_proj"), nq * hd, hidden, rank, default_scale, 0.2));
        let sink_lora = (i == 2).then(|| push_dense_lora(&mut lb, &mut rng, &format!("{lora_ap}.sink_proj"), nq, hidden, rank, default_scale, 0.2));
        let k_sconv_lora = (!is_sliding && i == 2).then(|| push_dense_lora(&mut lb, &mut rng, &format!("{lora_ap}.k_sconv.weight_proj"), nk * 4, hidden, rank, default_scale, 0.2));
        let v_sconv_lora = (!is_sliding && i == 3).then(|| push_dense_lora(&mut lb, &mut rng, &format!("{lora_ap}.v_sconv.weight_proj"), nk * 4, hidden, rank, default_scale, 0.2));
        let router_lora = (i == 0 || i == 2).then(|| {
            let rkey = if i == 0 {
                format!("{lora_lp}.mlp.gate_weight")
            } else {
                format!("{lora_lp}.mlp.gate")
            };
            push_dense_lora(&mut lb, &mut rng, &rkey, n_experts, hidden, rank, default_scale, 0.15)
        });

        let controllers = if loop_cfg.is_some_and(|(cs, ce, _)| i >= cs && i < ce) {
            let mut arr = Vec::new();
            for (ci, cname) in ["attn", "k", "v", "mlp"].iter().enumerate() {
                let cp = format!("{lp}.controllers.{cname}");
                let down = tb.push_bf16(
                    &format!("{cp}.down_weight"),
                    &[gate_rank, 2 * hidden],
                    &(0..gate_rank * 2 * hidden)
                        .map(|_| rng.f32(0.2))
                        .collect::<Vec<_>>(),
                );
                let forget = tb.push_bf16(
                    &format!("{cp}.forget_weight"),
                    &[hidden, gate_rank],
                    &(0..hidden * gate_rank)
                        .map(|_| rng.f32(0.2))
                        .collect::<Vec<_>>(),
                );
                let gain = tb.push_bf16(
                    &format!("{cp}.gain_weight"),
                    &[hidden, gate_rank],
                    &(0..hidden * gate_rank)
                        .map(|_| rng.f32(0.2))
                        .collect::<Vec<_>>(),
                );
                let lcp = format!("{lora_lp}.controllers.{cname}");
                let down_lora = (ci == 0 || ci == 3).then(|| {
                    push_dense_lora(&mut lb, &mut rng, &format!("{lcp}.down_weight"), gate_rank, 2 * hidden, rank, default_scale, 0.2)
                });
                let forget_lora = (ci == 1 || ci == 3).then(|| {
                    push_dense_lora(&mut lb, &mut rng, &format!("{lcp}.forget"), hidden, gate_rank, rank, default_scale, 0.2)
                });
                let gain_lora = (ci == 2 || ci == 3).then(|| {
                    push_dense_lora(&mut lb, &mut rng, &format!("{lcp}.gain_weight"), hidden, gate_rank, rank, default_scale, 0.2)
                });
                arr.push(OracleController {
                    down,
                    forget,
                    gain,
                    rank: gate_rank,
                    down_lora,
                    forget_lora,
                    gain_lora,
                });
            }
            Some(arr.try_into().ok().unwrap())
        } else {
            None
        };

        let (gate_exp, up_exp, down_exp) = if looped {
            if i < 3 {
                for p in ["gate_proj", "up_proj", "down_proj"] {
                    qcfg.insert(
                        format!("{lp}.mlp.switch_mlp.{p}"),
                        json!({"group_size": 16, "bits": 4, "mode": "nvfp4"}),
                    );
                }
                (
                    tb.push_experts_nvfp4(&format!("{lp}.mlp.switch_mlp.gate_proj"), n_experts, inter, hidden, &mut rng, 0.2),
                    tb.push_experts_nvfp4(&format!("{lp}.mlp.switch_mlp.up_proj"), n_experts, inter, hidden, &mut rng, 0.2),
                    tb.push_experts_nvfp4(&format!("{lp}.mlp.switch_mlp.down_proj"), n_experts, inter, hidden, &mut rng, 0.2),
                )
            } else {
                for p in ["gate_proj", "up_proj", "down_proj"] {
                    qcfg.insert(
                        format!("{lp}.mlp.switch_mlp.{p}"),
                        json!({"group_size": 32, "bits": 8, "mode": "mxfp8"}),
                    );
                }
                (
                    tb.push_experts_mxfp8(&format!("{lp}.mlp.switch_mlp.gate_proj"), n_experts, inter, hidden, &mut rng),
                    tb.push_experts_mxfp8(&format!("{lp}.mlp.switch_mlp.up_proj"), n_experts, inter, hidden, &mut rng),
                    tb.push_experts_mxfp8(&format!("{lp}.mlp.switch_mlp.down_proj"), n_experts, inter, hidden, &mut rng),
                )
            }
        } else if i < 2 {
            for p in ["gate_proj", "up_proj", "down_proj"] {
                qcfg.insert(
                    format!("{lp}.mlp.switch_mlp.{p}"),
                    json!({"group_size": 32, "bits": 8, "mode": "mxfp8"}),
                );
            }
            (
                tb.push_experts_mxfp8(&format!("{lp}.mlp.switch_mlp.gate_proj"), n_experts, inter, hidden, &mut rng),
                tb.push_experts_mxfp8(&format!("{lp}.mlp.switch_mlp.up_proj"), n_experts, inter, hidden, &mut rng),
                tb.push_experts_mxfp8(&format!("{lp}.mlp.switch_mlp.down_proj"), n_experts, inter, hidden, &mut rng),
            )
        } else {
            (
                tb.push_experts_affine4_g64(&format!("{lp}.mlp.switch_mlp.gate_proj"), n_experts, inter, hidden, &mut rng, 0.3),
                tb.push_experts_affine4_g64(&format!("{lp}.mlp.switch_mlp.up_proj"), n_experts, inter, hidden, &mut rng, 0.3),
                tb.push_experts_affine4_g64(&format!("{lp}.mlp.switch_mlp.down_proj"), n_experts, inter, hidden, &mut rng, 0.3),
            )
        };

        // 3D stacked MoE expert LoRAs exercising:
        // - layer 0: Tinker naming (`experts.w1/w3/w2`), shared-A / per-expert-B for w1 & w3, per-expert-A / shared-B for w2
        // - layer 2: HF/MLX naming (`switch_mlp.gate_proj/up_proj/down_proj`), per-expert A & B
        // - layer 3: `experts.gate_proj/down_proj` (partial subset: only w1 & w2!)
        let (moe_w1_lora, moe_w3_lora, moe_w2_lora) = match i {
            0 => (
                Some(push_moe_lora(&mut lb, &mut rng, &format!("{lora_lp}.mlp.experts.w1"), 1, n_experts, inter, hidden, rank, default_scale, 0.25)),
                Some(push_moe_lora(&mut lb, &mut rng, &format!("{lora_lp}.mlp.experts.w3"), 1, n_experts, inter, hidden, rank, default_scale, 0.25)),
                Some(push_moe_lora(&mut lb, &mut rng, &format!("{lora_lp}.mlp.experts.w2"), n_experts, 1, hidden, inter, rank, default_scale, 0.25)),
            ),
            2 => (
                Some(push_moe_lora(&mut lb, &mut rng, &format!("{lora_lp}.mlp.switch_mlp.gate_proj"), n_experts, n_experts, inter, hidden, rank, default_scale, 0.25)),
                Some(push_moe_lora(&mut lb, &mut rng, &format!("{lora_lp}.mlp.switch_mlp.up_proj"), n_experts, n_experts, inter, hidden, rank, default_scale, 0.25)),
                Some(push_moe_lora(&mut lb, &mut rng, &format!("{lora_lp}.mlp.switch_mlp.down_proj"), n_experts, n_experts, hidden, inter, rank, default_scale, 0.25)),
            ),
            3 => (
                Some(push_moe_lora(&mut lb, &mut rng, &format!("{lora_lp}.mlp.experts.gate_proj"), 1, 1, inter, hidden, rank, default_scale, 0.25)),
                None,
                Some(push_moe_lora(&mut lb, &mut rng, &format!("{lora_lp}.mlp.experts.down_proj"), n_experts, n_experts, hidden, inter, rank, default_scale, 0.25)),
            ),
            _ => (None, None, None),
        };

        layers.push(OracleLayer {
            is_sliding,
            attn_res_q,
            mlp_res_q,
            input_norm,
            q_norm,
            k_norm,
            v_norm,
            post_attn_norm,
            q_proj,
            k_proj,
            v_proj,
            r_proj,
            o_proj,
            gate_proj,
            sink_proj,
            q_lora,
            k_lora,
            v_lora,
            r_lora,
            o_lora,
            gate_lora,
            sink_lora,
            q_scale,
            rel_scale,
            rel_proj,
            k_sconv_static,
            v_sconv_static,
            k_sconv_proj,
            v_sconv_proj,
            k_sconv_lora,
            v_sconv_lora,
            attn_sconv,
            mlp_sconv,
            router_w,
            router_lora,
            router_bias,
            gate_exp,
            up_exp,
            down_exp,
            moe_w1_lora,
            moe_w3_lora,
            moe_w2_lora,
            controllers,
        });
    }

    tb.write_to(&model_dir.0.join("model.safetensors"));
    lb.write_to(&lora_dir.0.join("adapter_model.safetensors"));
    fs::write(
        lora_dir.0.join("adapter_config.json"),
        json!({
            "peft_type": "LORA",
            "r": rank,
            "lora_alpha": alpha,
            "use_rslora": use_rslora,
            "alpha_pattern": {
                "lm_head": head_alpha
            }
        })
        .to_string(),
    )
    .unwrap();

    let mut text_cfg = json!({
        "model_type": if looped { "inkling2_loop_text" } else { "inkling2_text" },
        "hidden_size": hidden,
        "num_hidden_layers": n_layers,
        "vocab_size": vocab,
        "unpadded_vocab_size": unpadded_vocab,
        "final_logit_softcapping": 30.0,
        "num_attention_heads": nq,
        "num_key_value_heads": nk,
        "head_dim": hd,
        "swa_num_attention_heads": nq,
        "swa_num_key_value_heads": nk,
        "swa_head_dim": hd,
        "d_rel": d_rel,
        "rel_extent": rel_extent,
        "sliding_window_size": sliding,
        "local_layer_ids": local_ids,
        "log_scaling_n_floor": 2.0,
        "log_scaling_alpha": 0.2,
        "rms_norm_eps": eps,
        "use_value_norm_no_gamma": true,
        "qk_l2_clip_threshold": 22.627417,
        "rel_l2_clip_threshold": 8.0,
        "sconv_kernel_size": 4,
        "n_layers_per_attn_res_block": layers_per_block,
        "attn_res_normalize_values": true,
        "n_routed_experts": n_experts,
        "num_experts_per_tok": top_k,
        "intermediate_size": inter,
        "mlp_gate_softcap": 4.0,
        "mlp_up_softcap": 25.0,
        "route_scale": 8.0,
        "use_gate_bias": true,
        "model_max_length": 1024
    });
    if let Some((cs, ce, np)) = loop_cfg {
        text_cfg.as_object_mut().unwrap().insert(
            "loop_config".into(),
            json!({
                "core_start": cs,
                "core_end": ce,
                "num_passes": np,
                "gate_rank": gate_rank
            }),
        );
    }
    let cfg = json!({
        "model_type": if looped { "inkling2_loop" } else { "inkling2" },
        "text_config": text_cfg,
        "quantization": Value::Object(qcfg),
    });
    fs::write(model_dir.0.join("config.json"), cfg.to_string()).unwrap();

    // Minimal WordLevel tokenizer so `Server` tests can boot directly on this fixture too.
    let mut vocab_map = Map::new();
    for i in 0..unpadded_vocab {
        vocab_map.insert(format!("tok{i}"), json!(i));
    }
    vocab_map.insert("<unk>".into(), json!(unpadded_vocab - 1));
    fs::write(
        model_dir.0.join("tokenizer.json"),
        json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": false},
            "model": {
                "type": "WordLevel",
                "vocab": Value::Object(vocab_map),
                "unk_token": "<unk>"
            }
        })
        .to_string(),
    )
    .unwrap();

    let visits = (0..layer_indices.len())
        .map(|_| OracleVisit::new())
        .collect();
    let oracle = OracleModel {
        hidden,
        inter,
        vocab,
        unpadded_vocab,
        nq,
        nk,
        hd,
        d_rel,
        rel_extent,
        sliding,
        eps,
        qk_clip: 22.627417,
        rel_clip: 8.0,
        log_floor: 2.0,
        log_alpha: 0.2,
        layers_per_block,
        n_experts,
        top_k,
        route_scale: 8.0,
        gate_softcap: 4.0,
        up_softcap: 25.0,
        final_softcap: 30.0,
        loop_cfg,
        layer_indices,
        embed,
        embed_norm,
        final_res_q,
        final_norm,
        lm_head,
        head_lora,
        message_queries,
        layers,
        visits,
    };
    (model_dir, lora_dir, oracle)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn lora_boundary_validation_rejects_invalid_configs_and_mismatches() {
    // 1) Reject unsupported PEFT options (use_dora, lora_bias, fan_in_fan_out).
    for flag in ["use_dora", "lora_bias", "fan_in_fan_out"] {
        let dir = TempDir::new("bad-opt");
        let mut lb = TensorBuilder::new();
        lb.push_bf16("layers.0.self_attn.q_proj.lora_A.weight", &[2, 4], &[0.1; 8]);
        lb.push_bf16("layers.0.self_attn.q_proj.lora_B.weight", &[4, 2], &[0.1; 8]);
        lb.write_to(&dir.0.join("adapter_model.safetensors"));
        let mut cfg = json!({"peft_type": "LORA", "r": 2, "lora_alpha": 4.0});
        cfg[flag] = json!(true);
        fs::write(dir.0.join("adapter_config.json"), cfg.to_string()).unwrap();
        let err = unsafe { LoraAdapter::open(&dir.0) }
            .err()
            .expect("unsupported flag must fail");
        assert!(err.contains(flag), "expected {flag} in error, got: {err}");
    }

    // 2) Reject path traversal in sharded adapter index.
    {
        let dir = TempDir::new("bad-path");
        fs::write(
            dir.0.join("adapter_config.json"),
            json!({"peft_type": "LORA", "r": 2, "lora_alpha": 4.0}).to_string(),
        )
        .unwrap();
        fs::write(
            dir.0.join("adapter_model.safetensors.index.json"),
            json!({"weight_map": {"a": "../escape.safetensors"}}).to_string(),
        )
        .unwrap();
        let err = unsafe { LoraAdapter::open(&dir.0) }
            .err()
            .expect("path traversal must fail");
        assert!(err.contains("escapes"), "unexpected error: {err}");
    }

    // 3) Reject dimension mismatch and 0-matched-modules against a real Inkling-2 checkpoint.
    let (model_dir, _, _) = build_inkling2_with_lora(false, 777, false);
    {
        let bad_dim = TempDir::new("bad-dim");
        let mut lb = TensorBuilder::new();
        lb.push_bf16("layers.0.self_attn.q_proj.lora_A.weight", &[4, 32], &[0.1; 128]);
        lb.push_bf16("layers.0.self_attn.q_proj.lora_B.weight", &[64, 4], &[0.1; 256]);
        lb.write_to(&bad_dim.0.join("adapter_model.safetensors"));
        fs::write(
            bad_dim.0.join("adapter_config.json"),
            json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8.0}).to_string(),
        )
        .unwrap();
        let mut ckpt = unsafe { Checkpoint::open(&model_dir.0) }.unwrap();
        ckpt.set_shared_cache_bytes(64 << 20);
        unsafe { ckpt.load_lora(&bad_dim.0) }.unwrap();
        let err = ckpt.decoder().err().expect("dim mismatch must fail");
        assert!(err.contains("dimension mismatch"), "unexpected error: {err}");
    }
    {
        let unmatched = TempDir::new("unmatched");
        let mut lb = TensorBuilder::new();
        lb.push_bf16("layers.99.nonexistent.lora_A.weight", &[4, 64], &[0.1; 256]);
        lb.push_bf16("layers.99.nonexistent.lora_B.weight", &[64, 4], &[0.1; 256]);
        lb.write_to(&unmatched.0.join("adapter_model.safetensors"));
        fs::write(
            unmatched.0.join("adapter_config.json"),
            json!({"peft_type": "LORA", "r": 4, "lora_alpha": 8.0}).to_string(),
        )
        .unwrap();
        let mut ckpt = unsafe { Checkpoint::open(&model_dir.0) }.unwrap();
        ckpt.set_shared_cache_bytes(64 << 20);
        unsafe { ckpt.load_lora(&unmatched.0) }.unwrap();
        let err = ckpt.decoder().err().expect("0 matched projections must fail");
        assert!(err.contains("matched 0"), "unexpected error: {err}");
    }

    // 4) Fail closed on unsupported model_type (e.g. qwen3_next).
    {
        let qdir = TempDir::new("qwen-unsupported");
        let (_, lora_dir, _) = build_inkling2_with_lora(false, 778, false);
        fs::write(
            qdir.0.join("config.json"),
            json!({
                "model_type": "qwen3_next",
                "num_hidden_layers": 1,
                "hidden_size": 2,
                "vocab_size": 5,
                "max_position_embeddings": 64
            })
            .to_string(),
        )
        .unwrap();
        let mut tb = TensorBuilder::new();
        tb.push_f32("model.embed_tokens.weight", &[5, 2], &[0.1; 10]);
        tb.write_to(&qdir.0.join("model.safetensors"));
        let mut ckpt = unsafe { Checkpoint::open(&qdir.0) }.unwrap();
        unsafe { ckpt.load_lora(&lora_dir.0) }.unwrap();
        let err = ckpt.decoder().err().expect("unsupported model_type must fail");
        assert!(err.contains("unsupported model_type"), "unexpected error: {err}");
    }
}

#[test]
fn inkling2_looped_and_flat_dense_and_moe_lora_matches_cpu_oracle() {
    for &(looped, seed, use_rslora) in &[(true, 20260401u64, false), (false, 20260402u64, true)] {
        let (model_dir, lora_dir, mut oracle) = build_inkling2_with_lora(looped, seed, use_rslora);
        let prompt = [1u32, 7, 3, 14, 5];
        let decode_toks = [9u32, 2, 11];

        // Base checkpoint without LoRA (to verify LoRA genuinely shifts logits).
        let mut base_ckpt = unsafe { Checkpoint::open(&model_dir.0) }.unwrap();
        base_ckpt.set_shared_cache_bytes(64 << 20);
        let base_logits = base_ckpt.decoder().unwrap().prefill(&prompt).unwrap();

        // Adapted checkpoint with LoRA.
        let mut ckpt = unsafe { Checkpoint::open(&model_dir.0) }.unwrap();
        ckpt.set_shared_cache_bytes(64 << 20);
        unsafe { ckpt.load_lora(&lora_dir.0) }.unwrap();
        assert!(ckpt.lora().is_some());

        let mut oracle_prefill = Vec::new();
        for (pos, &tok) in prompt.iter().enumerate() {
            oracle_prefill = oracle.step_token(tok, pos);
        }

        let mut dec = ckpt.decoder().unwrap();
        let gpu_prefill = dec.prefill(&prompt).unwrap();

        let base_shift = max_abs_diff(&base_logits, &gpu_prefill);
        assert!(
            base_shift > 0.1,
            "LoRA adapter should noticeably shift logits (looped={looped} shift={base_shift:.4})"
        );

        let prefill_diff = max_abs_diff(&gpu_prefill, &oracle_prefill);
        assert!(
            prefill_diff < 0.04,
            "prefill LoRA vs CPU oracle diff={prefill_diff:.4e} (looped={looped}, rslora={use_rslora})"
        );
        assert_eq!(
            greedy_token(&gpu_prefill).unwrap(),
            greedy_token(&oracle_prefill).unwrap(),
            "prefill greedy token mismatch (looped={looped})"
        );

        // Multi-step decode parity + single-wait check.
        let mut pos = prompt.len();
        for &tok in &decode_toks {
            let expected = oracle.step_token(tok, pos);
            let waits_before = ckpt.metal_waits();
            let got = dec.step(tok).unwrap();
            let waits_delta = ckpt.metal_waits() - waits_before;
            assert_eq!(
                waits_delta, 1,
                "single-token LoRA decode should use 1 Metal wait (got {waits_delta})"
            );
            let diff = max_abs_diff(&got, &expected);
            assert!(
                diff < 0.04,
                "decode step pos={pos} LoRA vs CPU oracle diff={diff:.4e} (looped={looped})"
            );
            assert_eq!(
                greedy_token(&got).unwrap(),
                greedy_token(&expected).unwrap(),
                "decode greedy token mismatch at pos={pos} (looped={looped})"
            );
            pos += 1;
        }

        // Second independent decoder shares the cached GPU LoRA buffer and matches bit-for-bit.
        let mut dec2 = ckpt.decoder().unwrap();
        let gpu_prefill2 = dec2.prefill(&prompt).unwrap();
        assert_eq!(gpu_prefill, gpu_prefill2);

        // Speculative linear & branching-tree verification with LoRA must match serial greedy.
        let mut serial_dec = ckpt.decoder().unwrap();
        let mut tok = serial_dec.greedy(&prompt).unwrap();
        let mut expected_seq = vec![tok];
        for _ in 0..4 {
            tok = serial_dec.greedy(&[tok]).unwrap();
            expected_seq.push(tok);
        }

        // Linear verify: supply 2 matching + 1 wrong draft.
        let mut lin_dec = ckpt.decoder().unwrap();
        let t0 = lin_dec.greedy(&prompt).unwrap();
        let wrong = (expected_seq[2] + 1) % 24;
        let lin_out = lin_dec
            .verify_greedy(t0, &[expected_seq[1], wrong, 0])
            .unwrap();
        assert_eq!(lin_out, vec![expected_seq[1], expected_seq[2]]);
        let lin_next = lin_dec.greedy(&[expected_seq[2]]).unwrap();
        assert_eq!(lin_next, expected_seq[3]);

        // Branching tree verify: root=t0, two children (wrong + right), grandchild under right.
        let mut tree_dec = ckpt.decoder().unwrap();
        let r0 = tree_dec.greedy(&prompt).unwrap();
        let wrong1 = (expected_seq[1] + 1) % 24;
        let tree_toks = [r0, wrong1, expected_seq[1], expected_seq[2]];
        let tree_parents = [-1i8, 0, 0, 2];
        let tree_out = tree_dec
            .verify_tree_greedy(&tree_toks, &tree_parents)
            .unwrap();
        assert_eq!(
            tree_out,
            vec![expected_seq[1], expected_seq[2], expected_seq[3]]
        );
        let tree_next = tree_dec.greedy(&[expected_seq[3]]).unwrap();
        assert_eq!(tree_next, expected_seq[4]);

        // Scheduler prefix-cache reuse (`clone_live` + shared cached GPU LoRA buffer).
        let mut sched = Scheduler::with_options(
            &ckpt,
            None,
            SchedulerOptions {
                max_sequences: 2,
                token_budget: 64,
                lookahead: 0,
                max_model_len: None,
                prefix_cache_entries: 4,
            },
        )
        .unwrap();
        sched.submit_with_cache("r1", prompt.to_vec(), 3).unwrap();
        let mut r1_out = Vec::new();
        while !sched.is_empty() {
            for ev in sched.tick().unwrap() {
                assert!(ev.error.is_none(), "scheduler r1 error: {:?}", ev.error);
                if let Some(t) = ev.token {
                    r1_out.push(t);
                }
            }
        }
        assert_eq!(r1_out, expected_seq[..3]);
        let mut prompt2 = prompt.to_vec();
        prompt2.push(expected_seq[0]);
        let cached = sched.submit_with_cache("r2", prompt2, 2).unwrap();
        assert!(cached > 0, "expected prefix cache hit with LoRA");
        let mut r2_out = Vec::new();
        while !sched.is_empty() {
            for ev in sched.tick().unwrap() {
                assert!(ev.error.is_none(), "scheduler r2 error: {:?}", ev.error);
                if let Some(t) = ev.token {
                    r2_out.push(t);
                }
            }
        }
        assert_eq!(r2_out, expected_seq[1..3]);
    }
}

fn http_get(addr: SocketAddr, path: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).unwrap();
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"
    )
    .unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let (head, body) = resp.split_once("\r\n\r\n").unwrap();
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, body.to_owned())
}

fn http_post_json(addr: SocketAddr, path: &str, body: &Value) -> (u16, String) {
    let payload = body.to_string();
    let mut stream = TcpStream::connect(addr).unwrap();
    write!(
        stream,
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    )
    .unwrap();
    let mut resp = String::new();
    stream.read_to_string(&mut resp).unwrap();
    let (head, body_out) = resp.split_once("\r\n\r\n").unwrap();
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, body_out.to_owned())
}

#[test]
fn lora_cli_flags_and_server_health_metadata() {
    let serve_args = parse_serve_args(&[
        "--model".into(),
        "/tmp/model".into(),
        "--lora".into(),
        "/tmp/my-lora".into(),
    ])
    .unwrap();
    assert_eq!(serve_args.lora, Some(PathBuf::from("/tmp/my-lora")));
    let srv_cfg = serve_args.into_server_config(
        PathBuf::from("/tmp/model"),
        "model".into(),
        None,
    );
    assert_eq!(srv_cfg.lora_dir, Some(PathBuf::from("/tmp/my-lora")));

    let chat_args = parse_chat_args(&[
        "--model=/tmp/model".into(),
        "--lora=/tmp/chat-lora".into(),
    ])
    .unwrap();
    assert_eq!(chat_args.lora, Some(PathBuf::from("/tmp/chat-lora")));

    // Boot real Server with Inkling-2 fixture + LoRA adapter and inspect `/health` + completions.
    let (model_dir, lora_dir, _) = build_inkling2_with_lora(false, 20260403, false);
    let mut cfg = ServerConfig::new(model_dir.0.clone());
    cfg.port = 0;
    cfg.shared_cache_bytes = 64 << 20;
    cfg.expert_cache_bytes = 0;
    cfg.lora_dir = Some(lora_dir.0.clone());

    let server = unsafe { Server::start(cfg) }.unwrap();
    let addr = server.local_addr();
    let shutdown = server.shutdown_handle();
    let meta = server.lora_meta().expect("server should expose lora_meta");
    assert_eq!(meta.0, 4);
    assert!(meta.1 > 0, "expected dense LoRA modules");
    assert!(meta.2 > 0, "expected MoE LoRA modules");

    let handle = thread::spawn(move || server.run());

    let (status, health_body) = http_get(addr, "/health");
    assert_eq!(status, 200);
    let health: Value = serde_json::from_str(&health_body).unwrap();
    assert_eq!(health["lora"]["enabled"], json!(true));
    assert_eq!(health["lora"]["rank"], json!(meta.0));
    assert_eq!(health["lora"]["dense_modules"], json!(meta.1));
    assert_eq!(health["lora"]["moe_modules"], json!(meta.2));

    let (cstatus, cbody) = http_post_json(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "test",
            "messages": [{"role": "user", "content": "tok1 tok2"}],
            "max_tokens": 3,
            "stream": false
        }),
    );
    assert_eq!(cstatus, 200, "chat completions failed: {cbody}");
    let cjson: Value = serde_json::from_str(&cbody).unwrap();
    assert!(cjson["choices"][0]["message"]["content"].is_string());

    shutdown.store(true, Ordering::Relaxed);
    handle.join().unwrap().unwrap();
}
