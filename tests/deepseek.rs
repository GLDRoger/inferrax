#![recursion_limit = "256"]

use half::bf16;
use inferrax::deepseek::{
    NumpyPcg64, build_compressed_token_map, compute_hash_multipliers, engram_layer_primes, oracle,
};
use inferrax::quant::{QuantFormat, QuantMatrix};
use inferrax::server::{ChatDelta, ChatFormatter, ChatTurn};
use inferrax::{Checkpoint, KvCacheMode, greedy_token};
use safetensors::{Dtype, tensor::TensorView};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_dir(tag: &str) -> PathBuf {
    let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "inferrax_ds_test_{}_{}_{}",
        std::process::id(),
        tag,
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

struct DetRng(u64);
impl DetRng {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn f32_range(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
    fn vec(&mut self, len: usize, scale: f32) -> Vec<f32> {
        (0..len).map(|_| self.f32_range(scale)).collect()
    }
}

struct TensorBuilder {
    entries: BTreeMap<String, (Dtype, Vec<usize>, Vec<u8>)>,
    quant_modules: BTreeMap<String, Value>,
    engram_tables: BTreeMap<String, Value>,
}

impl TensorBuilder {
    fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
            quant_modules: BTreeMap::new(),
            engram_tables: BTreeMap::new(),
        }
    }

    fn add_f32(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.entries.insert(name.into(), (Dtype::F32, shape, bytes));
    }

    fn add_bf16(&mut self, name: impl Into<String>, shape: Vec<usize>, vals: &[f32]) {
        let mut bytes = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            bytes.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
        }
        self.entries.insert(name.into(), (Dtype::BF16, shape, bytes));
    }

    /// Quantize a 2D matrix into real MLX MXFP8 (`U32 [rows, cols/4]` + `U8 [rows, cols/32]`)!
    fn add_mxfp8(&mut self, base: &str, rows: usize, cols: usize, vals: &[f32]) {
        assert_eq!(vals.len(), rows * cols);
        assert!(cols % 32 == 0);
        let qm = QuantMatrix::from_f32(QuantFormat::MxFp8, rows, cols, vals).expect("mxfp8 pack");
        let w_bytes = rows * cols;
        let s_bytes = rows * (cols / 32);
        let packed = qm.as_bytes();
        let w_raw = packed[..w_bytes].to_vec();
        let s_off = (w_bytes + 255) & !255;
        let s_raw = packed[s_off..s_off + s_bytes].to_vec();
        self.entries
            .insert(format!("{base}.weight"), (Dtype::U32, vec![rows, cols / 4], w_raw));
        self.entries
            .insert(format!("{base}.scales"), (Dtype::U8, vec![rows, cols / 32], s_raw));
        self.quant_modules
            .insert(base.to_owned(), json!({"bits": 8, "mode": "mxfp8"}));
    }

    /// Pack a 2D or 3D affine tensor (`bits` in 3|4, `group_size`, BF16 scales/biases) matching MLX!
    fn add_affine_2d(
        &mut self,
        base: &str,
        rows: usize,
        cols: usize,
        bits: usize,
        group: usize,
        vals: &[f32],
        is_engram: bool,
    ) {
        let (w, s, b) = quantize_affine_plane(rows, cols, bits, group, vals);
        let w_cols = (cols * bits) / 32;
        let p_cols = cols / group;
        self.entries
            .insert(format!("{base}.weight"), (Dtype::U32, vec![rows, w_cols], w));
        self.entries
            .insert(format!("{base}.scales"), (Dtype::BF16, vec![rows, p_cols], s));
        self.entries
            .insert(format!("{base}.biases"), (Dtype::BF16, vec![rows, p_cols], b));
        let spec = json!({"bits": bits, "group_size": group, "mode": "affine"});
        if is_engram {
            self.engram_tables.insert(base.to_owned(), spec);
        } else {
            self.quant_modules.insert(base.to_owned(), spec);
        }
    }

    /// Pack a 3D stacked expert tensor `[n_exp, rows, cols]` in affine `bits` (3 or 4) g64 BF16!
    fn add_affine_experts_3d(
        &mut self,
        base: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
        bits: usize,
        group: usize,
        rng: &mut DetRng,
        scale: f32,
        record_omlx: bool,
    ) {
        let mut all_w = Vec::new();
        let mut all_s = Vec::new();
        let mut all_b = Vec::new();
        for _ in 0..n_exp {
            let vals = rng.vec(rows * cols, scale);
            let (w, s, b) = quantize_affine_plane(rows, cols, bits, group, &vals);
            all_w.extend_from_slice(&w);
            all_s.extend_from_slice(&s);
            all_b.extend_from_slice(&b);
        }
        let w_cols = (cols * bits) / 32;
        let p_cols = cols / group;
        self.entries
            .insert(format!("{base}.weight"), (Dtype::U32, vec![n_exp, rows, w_cols], all_w));
        self.entries
            .insert(format!("{base}.scales"), (Dtype::BF16, vec![n_exp, rows, p_cols], all_s));
        self.entries
            .insert(format!("{base}.biases"), (Dtype::BF16, vec![n_exp, rows, p_cols], all_b));
        if record_omlx {
            self.quant_modules.insert(
                base.to_owned(),
                json!({"bits": bits, "group_size": group, "mode": "affine"}),
            );
        }
    }

    /// Pack a 3D stacked MXFP4 g32 UE8M0 expert tensor `[n_exp, rows, cols]`!
    fn add_mxfp4_experts_3d(
        &mut self,
        base: &str,
        n_exp: usize,
        rows: usize,
        cols: usize,
        rng: &mut DetRng,
        scale: f32,
    ) {
        let w_bytes = rows * (cols / 2);
        let s_bytes = rows * (cols / 32);
        let s_off = (w_bytes + 255) & !255;
        let mut all_w = Vec::with_capacity(n_exp * w_bytes);
        let mut all_s = Vec::with_capacity(n_exp * s_bytes);
        for _ in 0..n_exp {
            let vals = rng.vec(rows * cols, scale);
            let qm = QuantMatrix::from_f32(QuantFormat::MxFp4, rows, cols, &vals).expect("mxfp4 pack");
            let packed = qm.as_bytes();
            all_w.extend_from_slice(&packed[..w_bytes]);
            all_s.extend_from_slice(&packed[s_off..s_off + s_bytes]);
        }
        self.entries
            .insert(format!("{base}.weight"), (Dtype::U32, vec![n_exp, rows, cols / 8], all_w));
        self.entries
            .insert(format!("{base}.scales"), (Dtype::U8, vec![n_exp, rows, cols / 32], all_s));
        self.quant_modules
            .insert(base.to_owned(), json!({"bits": 4, "mode": "mxfp4"}));
    }

    fn write_checkpoint(&self, dir: &PathBuf, config: Value) {
        fs::write(
            dir.join("config.json"),
            serde_json::to_string_pretty(&config).unwrap(),
        )
        .unwrap();
        let views: Vec<(&str, TensorView<'_>)> = self
            .entries
            .iter()
            .map(|(k, (dt, sh, data))| {
                (k.as_str(), TensorView::new(*dt, sh.clone(), data).unwrap())
            })
            .collect();
        let bytes = safetensors::serialize(views, None).unwrap();
        fs::write(dir.join("model.safetensors"), bytes).unwrap();
    }
}

fn quantize_affine_plane(
    rows: usize,
    cols: usize,
    bits: usize,
    group: usize,
    vals: &[f32],
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    assert_eq!(vals.len(), rows * cols);
    assert!((cols * bits) % 32 == 0 && cols % group == 0);
    let row_bytes = (cols * bits) / 8;
    let groups = cols / group;
    let max_q = ((1u32 << bits) - 1) as f32;
    let mut w = vec![0u8; rows * row_bytes];
    let mut s = Vec::with_capacity(rows * groups * 2);
    let mut b = Vec::with_capacity(rows * groups * 2);
    for r in 0..rows {
        let row = &vals[r * cols..(r + 1) * cols];
        let wdst = &mut w[r * row_bytes..(r + 1) * row_bytes];
        for g in 0..groups {
            let gvals = &row[g * group..(g + 1) * group];
            let mn = gvals.iter().copied().fold(f32::INFINITY, f32::min);
            let mx = gvals.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sc = ((mx - mn) / max_q).max(1e-6);
            let sc_bf = bf16::from_f32(sc);
            let bi_bf = bf16::from_f32(mn);
            let sc_f = sc_bf.to_f32();
            let bi_f = bi_bf.to_f32();
            s.extend_from_slice(&sc_bf.to_le_bytes());
            b.extend_from_slice(&bi_bf.to_le_bytes());
            for (j, &v) in gvals.iter().enumerate() {
                let col = g * group + j;
                let code = ((v - bi_f) / sc_f).round().clamp(0.0, max_q) as u32;
                let bit = col * bits;
                let pos = bit / 8;
                let sh = bit % 8;
                let shifted = code << sh;
                wdst[pos] |= (shifted & 0xff) as u8;
                if pos + 1 < row_bytes {
                    wdst[pos + 1] |= ((shifted >> 8) & 0xff) as u8;
                }
            }
        }
    }
    (w, s, b)
}

/// Build a full-featured synthetic DeepSeek-V4.1 checkpoint covering:
/// - 6 backbone layers (sliding-only, Engram 4-bit g32, ratio=2 kv/idx source, ratio=2 consumer,
///   ratio=1 kv/idx/candidate source, ratio=1 uses_candidates consumer)
/// - 4-stream mHC, MXFP8 attention/shared, 3-bit affine g64 routed MoE
/// - Optional 2-layer DSpark/MTP drafter with MXFP4 g32 experts + Markov head!
fn build_synthetic_v41(dir: &PathBuf, with_mtp: bool) {
    build_synthetic_v41_shaped(dir, with_mtp, 128, 64);
}

fn build_synthetic_v41_shaped(dir: &PathBuf, with_mtp: bool, dim: usize, moe_inter: usize) {
    build_synthetic_v41_full(dir, with_mtp, dim, moe_inter, 4, 64, 16, 32);
}

fn build_synthetic_v41_full(
    dir: &PathBuf,
    with_mtp: bool,
    dim: usize,
    moe_inter: usize,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    idx_dim: usize,
) {
    let mut rng = DetRng::new(0xD541_CAFE);
    let mut tb = TensorBuilder::new();

    let vocab = 64usize;
    let n_layers = 6usize;
    let q_lora = 64usize;
    let o_groups = 2usize;
    let o_lora = 32usize;
    let group_in = (n_heads / o_groups) * head_dim;
    let hc_mult = 4usize;
    let window_size = 6usize;
    let idx_heads = 4usize;
    let idx_topk = 4usize;
    let cand_topk_blocks = 2usize;
    let cand_block_size = 2usize;
    let n_experts = 8usize;
    let top_k = 2usize;

    // Engram config on layer 1 (small prime table for fast synthetic test!)
    let engram_max_ngram = 4usize;
    let engram_n_heads = 2usize;
    let engram_head_dim = 32usize;
    let engram_vocab_base = 12u64;
    let engram_primes = engram_layer_primes(1, engram_max_ngram, engram_n_heads, engram_vocab_base);
    let engram_rows: usize = engram_primes[0]
        .iter()
        .flat_map(|v| v.iter())
        .map(|&p| p as usize)
        .sum();
    let engram_in_dim = (engram_max_ngram - 1) * engram_n_heads * engram_head_dim; // 3 * 2 * 32 = 192

    let n_mtp = if with_mtp { 2usize } else { 0usize };
    let dspark_block_size = 5usize;
    let dspark_n_experts = 6usize;
    let dspark_top_k = 2usize;
    let dspark_markov_rank = 32usize;
    let dspark_targets = vec![4usize, 5usize];

    let pfx = "language_model.";
    tb.add_bf16(format!("{pfx}embed.weight"), vec![vocab, dim], &rng.vec(vocab * dim, 0.25));
    tb.add_bf16(format!("{pfx}norm.weight"), vec![dim], &vec![1.0; dim]);
    tb.add_bf16(format!("{pfx}head.weight"), vec![vocab, dim], &rng.vec(vocab * dim, 0.15));

    let compress_ratios = [0usize, 0, 2, 2, 1, 1, 0, 0];
    let kv_sources = [2usize, 4];
    let idx_sources = [2usize, 4, 5];

    for li in 0..n_layers {
        let lp = format!("{pfx}layers.{li}");
        let ratio = compress_ratios[li];
        let is_kv = kv_sources.contains(&li);
        let is_idx = idx_sources.contains(&li);

        // Engram on layer 1
        if li == 1 {
            tb.add_affine_2d(
                &format!("{lp}.engram.embed"),
                engram_rows,
                engram_head_dim,
                4,
                32,
                &rng.vec(engram_rows * engram_head_dim, 0.3),
                true,
            );
            tb.add_mxfp8(
                &format!("{lp}.engram.wkv"),
                (hc_mult + 1) * dim,
                engram_in_dim,
                &rng.vec((hc_mult + 1) * dim * engram_in_dim, 0.12),
            );
            tb.add_bf16(format!("{lp}.engram.q_weight"), vec![hc_mult, dim], &vec![1.0; hc_mult * dim]);
            tb.add_bf16(format!("{lp}.engram.k_weight"), vec![hc_mult, dim], &vec![1.0; hc_mult * dim]);
        }

        // mHC weights
        let m_rows = (2 + hc_mult) * hc_mult;
        for kind in ["attn", "ffn"] {
            tb.add_f32(
                format!("{lp}.hc_{kind}_fn"),
                vec![m_rows, hc_mult * dim],
                &rng.vec(m_rows * hc_mult * dim, 0.05),
            );
            tb.add_f32(format!("{lp}.hc_{kind}_base"), vec![m_rows], &rng.vec(m_rows, 0.2));
            tb.add_f32(format!("{lp}.hc_{kind}_scale"), vec![3], &[0.1, 0.1, 0.1]);
        }
        tb.add_bf16(format!("{lp}.attn_norm.weight"), vec![dim], &vec![1.0; dim]);
        tb.add_bf16(format!("{lp}.ffn_norm.weight"), vec![dim], &vec![1.0; dim]);

        // Attention
        tb.add_f32(format!("{lp}.attn.attn_sink"), vec![n_heads], &rng.vec(n_heads, 0.2));
        tb.add_mxfp8(&format!("{lp}.attn.wq_a"), q_lora, dim, &rng.vec(q_lora * dim, 0.12));
        tb.add_bf16(format!("{lp}.attn.q_norm.weight"), vec![q_lora], &vec![1.0; q_lora]);
        tb.add_mxfp8(
            &format!("{lp}.attn.wq_b"),
            n_heads * head_dim,
            q_lora,
            &rng.vec(n_heads * head_dim * q_lora, 0.12),
        );
        tb.add_mxfp8(&format!("{lp}.attn.wkv"), head_dim, dim, &rng.vec(head_dim * dim, 0.12));
        tb.add_bf16(format!("{lp}.attn.kv_norm.weight"), vec![head_dim], &vec![1.0; head_dim]);
        let wo_a_scale = 0.12 * (128.0f32 / group_in as f32).sqrt();
        tb.add_bf16(
            format!("{lp}.attn.wo_a.weight"),
            vec![o_groups * o_lora, group_in],
            &rng.vec(o_groups * o_lora * group_in, wo_a_scale),
        );
        tb.add_mxfp8(
            &format!("{lp}.attn.wo_b"),
            dim,
            o_groups * o_lora,
            &rng.vec(dim * o_groups * o_lora, 0.12),
        );

        // Compressor
        if is_kv {
            tb.add_bf16(format!("{lp}.attn.compressor.norm.weight"), vec![head_dim], &vec![1.0; head_dim]);
            tb.add_bf16(
                format!("{lp}.attn.compressor.wkv.weight"),
                vec![head_dim, dim],
                &rng.vec(head_dim * dim, 0.12),
            );
            if ratio > 1 {
                tb.add_bf16(
                    format!("{lp}.attn.compressor.wgate.weight"),
                    vec![head_dim, dim],
                    &rng.vec(head_dim * dim, 0.15),
                );
            }
        }
        // Indexer
        if is_idx {
            tb.add_mxfp8(
                &format!("{lp}.attn.indexer.wq_b"),
                idx_heads * idx_dim,
                q_lora,
                &rng.vec(idx_heads * idx_dim * q_lora, 0.15),
            );
            tb.add_bf16(
                format!("{lp}.attn.indexer.weights_proj.weight"),
                vec![idx_heads, dim],
                &rng.vec(idx_heads * dim, 0.15),
            );
            if is_kv {
                tb.add_bf16(
                    format!("{lp}.attn.indexer.wk.weight"),
                    vec![idx_dim, head_dim],
                    &rng.vec(idx_dim * head_dim, 0.15),
                );
                tb.add_bf16(format!("{lp}.attn.indexer.k_norm.weight"), vec![idx_dim], &vec![1.0; idx_dim]);
            }
        }

        // FFN: Gate + Shared Experts (MXFP8) + Routed Experts (3-bit affine g64!)
        tb.add_bf16(format!("{lp}.ffn.gate.weight"), vec![n_experts, dim], &rng.vec(n_experts * dim, 0.2));
        tb.add_f32(format!("{lp}.ffn.gate.bias"), vec![n_experts], &rng.vec(n_experts, 0.05));
        tb.add_mxfp8(&format!("{lp}.ffn.shared_experts.w1"), moe_inter, dim, &rng.vec(moe_inter * dim, 0.1));
        tb.add_mxfp8(&format!("{lp}.ffn.shared_experts.w3"), moe_inter, dim, &rng.vec(moe_inter * dim, 0.1));
        tb.add_mxfp8(&format!("{lp}.ffn.shared_experts.w2"), dim, moe_inter, &rng.vec(dim * moe_inter, 0.1));
        tb.add_affine_experts_3d(&format!("{lp}.ffn.experts.w1"), n_experts, moe_inter, dim, 3, 64, &mut rng, 0.1, true);
        tb.add_affine_experts_3d(&format!("{lp}.ffn.experts.w3"), n_experts, moe_inter, dim, 3, 64, &mut rng, 0.1, true);
        tb.add_affine_experts_3d(&format!("{lp}.ffn.experts.w2"), n_experts, dim, moe_inter, 3, 64, &mut rng, 0.1, true);
    }

    // Optional DSpark / MTP 2-layer drafter with MXFP4 experts + Markov head!
    for mi in 0..n_mtp {
        let mp = format!("{pfx}mtp.{mi}");
        if mi == 0 {
            tb.add_mxfp8(
                &format!("{mp}.main_proj"),
                dim,
                dspark_targets.len() * dim,
                &rng.vec(dim * dspark_targets.len() * dim, 0.1),
            );
            tb.add_bf16(format!("{mp}.main_norm.weight"), vec![dim], &vec![1.0; dim]);
        }
        if mi + 1 == n_mtp {
            tb.add_bf16(format!("{mp}.norm.weight"), vec![dim], &vec![1.0; dim]);
            tb.add_bf16(
                format!("{mp}.markov_head.embed.weight"),
                vec![vocab, dspark_markov_rank],
                &rng.vec(vocab * dspark_markov_rank, 0.2),
            );
            tb.add_bf16(
                format!("{mp}.markov_head.head.weight"),
                vec![vocab, dspark_markov_rank],
                &rng.vec(vocab * dspark_markov_rank, 0.2),
            );
        }
        let m_rows = (2 + hc_mult) * hc_mult;
        for kind in ["attn", "ffn"] {
            tb.add_f32(
                format!("{mp}.hc_{kind}_fn"),
                vec![m_rows, hc_mult * dim],
                &rng.vec(m_rows * hc_mult * dim, 0.05),
            );
            tb.add_f32(format!("{mp}.hc_{kind}_base"), vec![m_rows], &rng.vec(m_rows, 0.2));
            tb.add_f32(format!("{mp}.hc_{kind}_scale"), vec![3], &[0.1, 0.1, 0.1]);
        }
        tb.add_bf16(format!("{mp}.attn_norm.weight"), vec![dim], &vec![1.0; dim]);
        tb.add_bf16(format!("{mp}.ffn_norm.weight"), vec![dim], &vec![1.0; dim]);
        tb.add_f32(format!("{mp}.attn.attn_sink"), vec![n_heads], &rng.vec(n_heads, 0.2));
        tb.add_mxfp8(&format!("{mp}.attn.wq_a"), q_lora, dim, &rng.vec(q_lora * dim, 0.12));
        tb.add_bf16(format!("{mp}.attn.q_norm.weight"), vec![q_lora], &vec![1.0; q_lora]);
        tb.add_mxfp8(
            &format!("{mp}.attn.wq_b"),
            n_heads * head_dim,
            q_lora,
            &rng.vec(n_heads * head_dim * q_lora, 0.12),
        );
        tb.add_mxfp8(&format!("{mp}.attn.wkv"), head_dim, dim, &rng.vec(head_dim * dim, 0.12));
        tb.add_bf16(format!("{mp}.attn.kv_norm.weight"), vec![head_dim], &vec![1.0; head_dim]);
        tb.add_bf16(
            format!("{mp}.attn.wo_a.weight"),
            vec![o_groups * o_lora, group_in],
            &rng.vec(o_groups * o_lora * group_in, 0.12),
        );
        tb.add_mxfp8(
            &format!("{mp}.attn.wo_b"),
            dim,
            o_groups * o_lora,
            &rng.vec(dim * o_groups * o_lora, 0.12),
        );
        tb.add_bf16(format!("{mp}.ffn.gate.weight"), vec![dspark_n_experts, dim], &rng.vec(dspark_n_experts * dim, 0.2));
        tb.add_f32(format!("{mp}.ffn.gate.bias"), vec![dspark_n_experts], &rng.vec(dspark_n_experts, 0.05));
        tb.add_mxfp8(&format!("{mp}.ffn.shared_experts.w1"), moe_inter, dim, &rng.vec(moe_inter * dim, 0.1));
        tb.add_mxfp8(&format!("{mp}.ffn.shared_experts.w3"), moe_inter, dim, &rng.vec(moe_inter * dim, 0.1));
        tb.add_mxfp8(&format!("{mp}.ffn.shared_experts.w2"), dim, moe_inter, &rng.vec(dim * moe_inter, 0.1));
        tb.add_mxfp4_experts_3d(&format!("{mp}.ffn.experts.w1"), dspark_n_experts, moe_inter, dim, &mut rng, 0.1);
        tb.add_mxfp4_experts_3d(&format!("{mp}.ffn.experts.w3"), dspark_n_experts, moe_inter, dim, &mut rng, 0.1);
        tb.add_mxfp4_experts_3d(&format!("{mp}.ffn.experts.w2"), dspark_n_experts, dim, moe_inter, &mut rng, 0.1);
    }

    let config = json!({
        "model_type": "deepseek_v41",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "text_config": {
            "model_type": "deepseek_v41_text",
            "vocab_size": vocab,
            "hidden_size": dim,
            "moe_intermediate_size": moe_inter,
            "num_hidden_layers": n_layers,
            "num_attention_heads": n_heads,
            "num_key_value_heads": 1,
            "head_dim": head_dim,
            "qk_rope_head_dim": rope_dim,
            "q_lora_rank": q_lora,
            "o_lora_rank": o_lora,
            "o_groups": o_groups,
            "swiglu_limit": 10.0,
            "rms_norm_eps": 1e-20,
            "max_position_embeddings": 1024,
            "rope_theta": 10000,
            "compress_rope_theta": 160000,
            "rope_scaling": {
                "rope_type": "yarn",
                "factor": 16,
                "beta_fast": 32,
                "beta_slow": 1,
                "original_max_position_embeddings": 64
            },
            "n_routed_experts": n_experts,
            "n_shared_experts": 1,
            "num_experts_per_tok": top_k,
            "scoring_func": "sqrtsoftplus",
            "norm_topk_prob": true,
            "routed_scaling_factor": 1.5,
            "sliding_window": window_size,
            "compress_ratios": &compress_ratios[..n_layers + n_mtp],
            "kv_source_layer_ids": kv_sources,
            "index_source_layer_ids": idx_sources,
            "index_n_heads": idx_heads,
            "index_head_dim": idx_dim,
            "index_topk": idx_topk,
            "candidate_source_layer_id": 4,
            "candidate_topk_blocks": cand_topk_blocks,
            "candidate_block_size": cand_block_size,
            "hc_mult": hc_mult,
            "hc_sinkhorn_iters": 20,
            "hc_eps": 1e-6,
            "engram_layer_ids": [1],
            "engram_num_embeddings": [engram_rows],
            "engram_max_ngram_size": engram_max_ngram,
            "engram_vocab_size": engram_vocab_base,
            "engram_n_heads": engram_n_heads,
            "engram_head_dim": engram_head_dim,
            "engram_pad_token_id": 2,
            "engram_compressed_vocab_size": vocab,
            "num_nextn_predict_layers": n_mtp,
            "dspark_block_size": dspark_block_size,
            "dspark_noise_token_id": 3,
            "dspark_target_layer_ids": dspark_targets,
            "dspark_markov_rank": dspark_markov_rank,
            "dspark_n_routed_experts": dspark_n_experts,
            "dspark_num_experts_per_tok": dspark_top_k
        },
        "omlx_deepseek_v41": {
            "version": 1,
            "quantized_modules": tb.quant_modules,
            "engram_tables": tb.engram_tables
        }
    });
    tb.write_checkpoint(dir, config);
}

fn build_synthetic_v3(dir: &PathBuf) {
    let mut rng = DetRng::new(0xD530_BEEF);
    let mut tb = TensorBuilder::new();

    let vocab = 64usize;
    let dim = 128usize;
    let dense_inter = 128usize;
    let moe_inter = 64usize;
    let n_layers = 2usize;
    let n_heads = 4usize;
    let qk_nope = 32usize;
    let qk_rope = 16usize;
    let v_dim = 32usize;
    let kv_rank = 64usize;
    let q_lora = 64usize;
    let n_experts = 8usize;
    let top_k = 2usize;
    let pfx = "model.";

    tb.add_bf16(format!("{pfx}embed_tokens.weight"), vec![vocab, dim], &rng.vec(vocab * dim, 0.25));
    tb.add_bf16(format!("{pfx}norm.weight"), vec![dim], &vec![1.0; dim]);
    tb.add_bf16("lm_head.weight", vec![vocab, dim], &rng.vec(vocab * dim, 0.15));

    for li in 0..n_layers {
        let lp = format!("{pfx}layers.{li}");
        tb.add_bf16(format!("{lp}.input_layernorm.weight"), vec![dim], &vec![1.0; dim]);
        tb.add_bf16(format!("{lp}.post_attention_layernorm.weight"), vec![dim], &vec![1.0; dim]);
        tb.add_bf16(format!("{lp}.self_attn.q_a_proj.weight"), vec![q_lora, dim], &rng.vec(q_lora * dim, 0.12));
        tb.add_bf16(format!("{lp}.self_attn.q_a_layernorm.weight"), vec![q_lora], &vec![1.0; q_lora]);
        tb.add_bf16(
            format!("{lp}.self_attn.q_b_proj.weight"),
            vec![n_heads * (qk_nope + qk_rope), q_lora],
            &rng.vec(n_heads * (qk_nope + qk_rope) * q_lora, 0.12),
        );
        tb.add_bf16(
            format!("{lp}.self_attn.kv_a_proj_with_mqa.weight"),
            vec![kv_rank + qk_rope, dim],
            &rng.vec((kv_rank + qk_rope) * dim, 0.12),
        );
        tb.add_bf16(format!("{lp}.self_attn.kv_a_layernorm.weight"), vec![kv_rank], &vec![1.0; kv_rank]);
        tb.add_bf16(
            format!("{lp}.self_attn.kv_b_proj.weight"),
            vec![n_heads * (qk_nope + v_dim), kv_rank],
            &rng.vec(n_heads * (qk_nope + v_dim) * kv_rank, 0.12),
        );
        tb.add_bf16(
            format!("{lp}.self_attn.o_proj.weight"),
            vec![dim, n_heads * v_dim],
            &rng.vec(dim * n_heads * v_dim, 0.12),
        );

        if li == 0 {
            tb.add_bf16(format!("{lp}.mlp.gate_proj.weight"), vec![dense_inter, dim], &rng.vec(dense_inter * dim, 0.1));
            tb.add_bf16(format!("{lp}.mlp.up_proj.weight"), vec![dense_inter, dim], &rng.vec(dense_inter * dim, 0.1));
            tb.add_bf16(format!("{lp}.mlp.down_proj.weight"), vec![dim, dense_inter], &rng.vec(dim * dense_inter, 0.1));
        } else {
            tb.add_bf16(format!("{lp}.mlp.gate.weight"), vec![n_experts, dim], &rng.vec(n_experts * dim, 0.2));
            tb.add_f32(format!("{lp}.mlp.gate.e_score_correction_bias"), vec![n_experts], &rng.vec(n_experts, 0.05));
            tb.add_bf16(format!("{lp}.mlp.shared_experts.gate_proj.weight"), vec![moe_inter, dim], &rng.vec(moe_inter * dim, 0.1));
            tb.add_bf16(format!("{lp}.mlp.shared_experts.up_proj.weight"), vec![moe_inter, dim], &rng.vec(moe_inter * dim, 0.1));
            tb.add_bf16(format!("{lp}.mlp.shared_experts.down_proj.weight"), vec![dim, moe_inter], &rng.vec(dim * moe_inter, 0.1));
            tb.add_affine_experts_3d(&format!("{lp}.mlp.switch_mlp.gate_proj"), n_experts, moe_inter, dim, 4, 64, &mut rng, 0.1, false);
            tb.add_affine_experts_3d(&format!("{lp}.mlp.switch_mlp.up_proj"), n_experts, moe_inter, dim, 4, 64, &mut rng, 0.1, false);
            tb.add_affine_experts_3d(&format!("{lp}.mlp.switch_mlp.down_proj"), n_experts, dim, moe_inter, 4, 64, &mut rng, 0.1, false);
        }
    }

    let config = json!({
        "model_type": "deepseek_v3",
        "vocab_size": vocab,
        "hidden_size": dim,
        "intermediate_size": dense_inter,
        "moe_intermediate_size": moe_inter,
        "num_hidden_layers": n_layers,
        "first_k_dense_replace": 1,
        "num_attention_heads": n_heads,
        "qk_nope_head_dim": qk_nope,
        "qk_rope_head_dim": qk_rope,
        "v_head_dim": v_dim,
        "kv_lora_rank": kv_rank,
        "q_lora_rank": q_lora,
        "n_routed_experts": n_experts,
        "num_experts_per_tok": top_k,
        "n_shared_experts": 1,
        "n_group": 2,
        "topk_group": 1,
        "routed_scaling_factor": 2.5,
        "scoring_func": "sigmoid",
        "norm_topk_prob": true,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "max_position_embeddings": 1024,
        "rope_scaling": {
            "type": "yarn",
            "factor": 40.0,
            "original_max_position_embeddings": 4096,
            "beta_fast": 32,
            "beta_slow": 1,
            "mscale": 1.0,
            "mscale_all_dim": 1.0
        },
        "quantization": {
            "bits": 4,
            "group_size": 64
        }
    });
    tb.write_checkpoint(dir, config);
}

#[test]
fn engram_primes_and_numpy_pcg64_exact() {
    // 1. Exact prime totals matching real 355 GiB DeepSeek-V4.1 checkpoint config.json!
    let primes = engram_layer_primes(2, 4, 8, 16_000_000);
    let totals: Vec<u64> = primes
        .iter()
        .map(|l| l.iter().flat_map(|ng| ng.iter()).copied().sum())
        .collect();
    assert_eq!(totals, vec![384_006_168, 384_016_682]);

    // 2. Bit-exact NumPy SeedSequence + PCG64 test vector for seed 12345!
    let mut rng = NumpyPcg64::from_seed(12345);
    let r0 = rng.next_f64();
    assert_eq!(
        r0.to_bits(),
        0.22733602246716966_f64.to_bits(),
        "PCG64 mismatch: got {r0:.17}"
    );

    // 3. Odd positive multipliers within safe int64 product bound
    let mults = compute_hash_multipliers(&[1, 14], 4, 99_092);
    assert_eq!(mults.len(), 2);
    for row in &mults {
        assert_eq!(row.len(), 4);
        for &m in row {
            assert_eq!(m & 1, 1, "multiplier must be odd");
            assert!(m < (i64::MAX as u64) / 99_092);
        }
    }

    // 4. If real checkpoint tokenizer.json is present on disk, verify exact 99092 compressed vocab!
    let real_tok = PathBuf::from(
        "/Users/erfan/.cache/huggingface/hub/models--Xylolabs--DeepSeek-V4.1-Flash-1214-Uncensored-MLX-3bit/snapshots/caf5e23b97c2650b9d471321c9454cbbe4d2f3b3/tokenizer.json",
    );
    if real_tok.is_file() {
        let tok = tokenizers::Tokenizer::from_file(&real_tok).expect("load real tokenizer");
        let (map, vlen) = build_compressed_token_map(&tok).expect("build compressed map");
        assert_eq!(vlen, 99_092, "Engram compressed vocab size must match config.json");
        assert_eq!(map.len(), tok.get_vocab_size(true));
    }
}

#[test]
fn deepseek_v41_cpu_oracle_parity_all_features() {
    let dir = fresh_dir("v41_oracle");
    build_synthetic_v41(&dir, false);
    let tokens: Vec<u32> = (0..18).map(|i| (i * 7 + 5) % 64).collect();

    // Pure CPU mathematical oracle
    let c_ref = unsafe { Checkpoint::open(&dir) }.expect("open v41 ref");
    let cpu_logits = oracle::forward_v41_cpu(&c_ref, &tokens).expect("cpu oracle");
    let cpu_next = greedy_token(&cpu_logits).expect("cpu greedy");

    for kv_mode in [KvCacheMode::Fp32, KvCacheMode::Fp16, KvCacheMode::Int8] {
        let mut c = unsafe { Checkpoint::open(&dir) }.expect("open v41 gpu");
        c.set_shared_cache_bytes(256 << 20);
        c.set_kv_cache(kv_mode);

        let mut dec_prefill = c.decoder_with_max_model_len(Some(128)).expect("decoder prefill");
        let gpu_prefill = dec_prefill.prefill(&tokens).expect("gpu prefill");
        let mut dec_step = c.decoder_with_max_model_len(Some(128)).expect("decoder step");
        let mut step_logits = Vec::new();
        for &tok in &tokens {
            step_logits = dec_step.step(tok).expect("gpu step");
        }
        let max_err = gpu_prefill
            .iter()
            .zip(&cpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let step_vs_cpu = step_logits
            .iter()
            .zip(&cpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let step_vs_prefill = step_logits
            .iter()
            .zip(&gpu_prefill)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let tol = match kv_mode {
            KvCacheMode::Fp32 => 5e-3,
            KvCacheMode::Fp16 => 1e-2,
            KvCacheMode::Int8 => 5e-2,
        };
        assert!(
            max_err < tol,
            "V4.1 prefill vs CPU oracle ({kv_mode:?}): max_err={max_err} >= {tol}"
        );
        assert!(
            step_vs_cpu < tol,
            "V4.1 step vs CPU oracle ({kv_mode:?}): max_err={step_vs_cpu} >= {tol}"
        );
        assert_eq!(
            greedy_token(&gpu_prefill).unwrap(),
            cpu_next,
            "V4.1 prefill greedy token mismatch ({kv_mode:?})"
        );
        assert!(
            step_vs_prefill < tol,
            "V4.1 step vs prefill ({kv_mode:?}): max_diff={step_vs_prefill}"
        );

        // C) Continue decoding 4 more tokens via `greedy()` vs `step()`!
        let mut next_tok = cpu_next;
        for s in 0..4 {
            let g_id = dec_prefill.greedy(&[next_tok]).expect("gpu greedy");
            let s_logits = dec_step.step(next_tok).expect("gpu step cont");
            let s_id = greedy_token(&s_logits).unwrap();
            assert_eq!(g_id, s_id, "V4.1 greedy() vs step() mismatch at +{s} ({kv_mode:?})");
            next_tok = g_id;
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_slab_overlap_and_seq3_fast_path_oracle_parity() {
    // dim=256, inter=256 -> expert plane >= 16 KiB (enables real ExpertCache slabs!),
    // exercises seq3_dot<4,1,1> 3-bit affine fast paths (w13_u3, w2_u3 4-row, grouped w13/w2),
    // emlx_ds_v41_overlap_hits + resume_mode=2 GPU-I/O overlap, and async background Engram!
    let dir = fresh_dir("v41_slab_overlap");
    build_synthetic_v41_shaped(&dir, true, 256, 256);
    let tokens: Vec<u32> = (0..12).map(|i| (i * 11 + 3) % 64).collect();

    let c_ref = unsafe { Checkpoint::open(&dir) }.expect("open slab ref");
    let cpu_logits = oracle::forward_v41_cpu(&c_ref, &tokens).expect("cpu oracle");
    let cpu_next = greedy_token(&cpu_logits).expect("cpu greedy");

    let mut c = unsafe { Checkpoint::open(&dir) }.expect("open slab gpu");
    c.set_shared_cache_bytes(256 << 20);
    c.set_expert_cache_bytes(128 << 20).expect("set slab expert cache");
    c.set_kv_cache(KvCacheMode::Fp32);

    // Cold step-by-step decode exercises partial hit + miss overlap_hits + resume_mode=2 + async Engram!
    let mut dec_step = c.decoder_with_max_model_len(Some(128)).expect("decoder slab step");
    let mut step_logits = Vec::new();
    for &tok in &tokens {
        step_logits = dec_step.step(tok).expect("slab step");
    }
    let step_err = step_logits
        .iter()
        .zip(&cpu_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        step_err < 5e-3,
        "V4.1 slab overlap_hits + seq3 fast path step vs CPU oracle: max_err={step_err}"
    );
    assert_eq!(greedy_token(&step_logits).unwrap(), cpu_next);

    // Fresh cold Checkpoint for prefill (exercises grouped seq3_dot_at + overlap_hits on count > 1!)
    let mut c2 = unsafe { Checkpoint::open(&dir) }.expect("open slab gpu 2");
    c2.set_shared_cache_bytes(256 << 20);
    c2.set_expert_cache_bytes(128 << 20).expect("set slab expert cache 2");
    c2.set_kv_cache(KvCacheMode::Fp32);
    let mut dec_pre = c2.decoder_with_max_model_len(Some(128)).expect("decoder slab prefill");
    let pre_logits = dec_pre.prefill(&tokens).expect("slab prefill");
    let pre_err = pre_logits
        .iter()
        .zip(&cpu_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        pre_err < 5e-3,
        "V4.1 slab overlap_hits + grouped seq3 prefill vs CPU oracle: max_err={pre_err}"
    );
    assert_eq!(greedy_token(&pre_logits).unwrap(), cpu_next);

    // Also verify ordinary vs MTP speculative decode parity on slabbed MXFP4 MTP experts!
    let mut dec_mtp = c2.decoder_with_max_model_len(Some(128)).expect("decoder slab mtp");
    dec_mtp.enable_mtp().expect("enable slab mtp");
    let first_ref = greedy_token(&pre_logits).unwrap();
    let mut ref_toks = vec![first_ref];
    for _ in 0..8 {
        let next = dec_pre.greedy(&[*ref_toks.last().unwrap()]).expect("ref greedy");
        ref_toks.push(next);
    }
    let mtp_pre = dec_mtp.prefill(&tokens).expect("mtp slab prefill");
    let mut mtp_toks = vec![greedy_token(&mtp_pre).unwrap()];
    while mtp_toks.len() < ref_toks.len() {
        let cur = *mtp_toks.last().unwrap();
        let drafts = dec_mtp.propose_mtp(cur, 3).expect("mtp slab propose");
        let emitted = dec_mtp.verify_greedy(cur, &drafts).expect("mtp slab verify");
        for id in emitted {
            if mtp_toks.len() < ref_toks.len() {
                mtp_toks.push(id);
            }
        }
    }
    assert_eq!(mtp_toks, ref_toks, "V4.1 slab MTP vs ordinary greedy parity mismatch");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_mtp_dspark_speculation_and_rollback_parity() {
    let dir = fresh_dir("v41_mtp");
    build_synthetic_v41(&dir, true);

    let prompt: Vec<u32> = vec![4, 11, 19, 27, 35, 42, 7, 15, 23];

    for kv_mode in [KvCacheMode::Fp32, KvCacheMode::Fp16] {
        let mut c = unsafe { Checkpoint::open(&dir) }.expect("open v41 mtp");
        c.set_shared_cache_bytes(256 << 20);
        c.set_kv_cache(kv_mode);
        assert!(c.has_deepseek_v41_mtp(), "checkpoint must advertise native V4.1 MTP");
        assert_eq!(c.default_mtp_lookahead(), 5);

        // 1. Reference ordinary sequential greedy decoding for 16 tokens
        let mut ref_dec = c.decoder_with_max_model_len(Some(128)).expect("ref dec");
        let mut ref_seq = Vec::new();
        let mut cur = ref_dec.greedy(&prompt).expect("ref prefill");
        ref_seq.push(cur);
        for _ in 0..15 {
            cur = ref_dec.greedy(&[cur]).expect("ref step");
            ref_seq.push(cur);
        }

        // 2. Speculative MTP decoding (natural drafts + forced 0-accept + partial-accept + full-accept!)
        let mut mtp_dec = c.decoder_with_max_model_len(Some(128)).expect("mtp dec");
        assert!(mtp_dec.has_builtin_mtp());
        mtp_dec.enable_mtp().expect("enable mtp");

        let mut mtp_seq = Vec::new();
        let mut anchor = mtp_dec.greedy(&prompt).expect("mtp prefill");
        mtp_seq.push(anchor);
        let mut round = 0usize;
        while mtp_seq.len() < ref_seq.len() {
            let mut drafts = mtp_dec.propose_mtp(anchor, 5).expect("propose_mtp");
            assert_eq!(drafts.len(), 5, "DSpark block_size=5 must propose 5 draft tokens");
            // Explicitly exercise all 3 rollback regimes across rounds!
            let pos_idx = mtp_seq.len();
            if round == 0 {
                // Force 0-accept rollback!
                drafts[0] = (ref_seq[pos_idx] + 1) % 64;
            } else if round == 1 && pos_idx + 2 < ref_seq.len() {
                // Force partial-accept (2 accepted, 3 rejected) rollback!
                drafts[0] = ref_seq[pos_idx];
                drafts[1] = ref_seq[pos_idx + 1];
                drafts[2] = (ref_seq[pos_idx + 2] + 1) % 64;
            } else if round == 2 && pos_idx + 5 <= ref_seq.len() {
                // Force full 5-accept (bonus token, zero rollback)!
                for i in 0..5 {
                    drafts[i] = ref_seq[pos_idx + i];
                }
            }
            let emitted = mtp_dec.verify_greedy(anchor, &drafts).expect("verify_greedy");
            assert!(!emitted.is_empty() && emitted.len() <= 6);
            for &tok in &emitted {
                if mtp_seq.len() < ref_seq.len() {
                    mtp_seq.push(tok);
                }
            }
            anchor = *emitted.last().unwrap();
            round += 1;
        }

        assert_eq!(
            mtp_seq, ref_seq,
            "DeepSeek-V4.1 MTP speculative decode must be 100% bit-exact with sequential greedy ({kv_mode:?})!"
        );

        // Verify window clamping: synthetic window_size == 6 -> 6+ drafts (7+ total tokens) must be rejected!
        let oversized_drafts = vec![1u32; 6];
        assert!(
            mtp_dec.verify_greedy(anchor, &oversized_drafts).is_err(),
            "verify_greedy must reject verify spans exceeding sliding window_size"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v3_absorbed_mla_and_grouped_moe_oracle_parity() {
    let dir = fresh_dir("v3_oracle");
    build_synthetic_v3(&dir);
    let tokens: Vec<u32> = vec![3, 12, 25, 41, 7, 18, 52, 9];

    let c_ref = unsafe { Checkpoint::open(&dir) }.expect("open v3 ref");
    let cpu_logits = oracle::forward_v3_cpu(&c_ref, &tokens).expect("v3 cpu oracle");
    let cpu_next = greedy_token(&cpu_logits).expect("v3 cpu greedy");

    for kv_mode in [KvCacheMode::Fp32, KvCacheMode::Fp16, KvCacheMode::Int8] {
        let mut c = unsafe { Checkpoint::open(&dir) }.expect("open v3 gpu");
        c.set_kv_cache(kv_mode);

        let mut dec = c.decoder_with_max_model_len(Some(128)).expect("v3 dec");
        let gpu_logits = dec.prefill(&tokens).expect("v3 prefill");
        let max_err = gpu_logits
            .iter()
            .zip(&cpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let tol = match kv_mode {
            KvCacheMode::Fp32 => 5e-3,
            KvCacheMode::Fp16 => 1e-2,
            KvCacheMode::Int8 => 5e-2,
        };
        assert!(
            max_err < tol,
            "DeepSeek-V3 absorbed MLA vs CPU oracle ({kv_mode:?}): max_err={max_err} >= {tol}"
        );
        if kv_mode != KvCacheMode::Int8 {
            assert_eq!(
                greedy_token(&gpu_logits).unwrap(),
                cpu_next,
                "DeepSeek-V3 greedy mismatch ({kv_mode:?})"
            );
        }
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_chat_template_and_dsml_stream_parser() {
    let real_dir = PathBuf::from(
        "/Users/erfan/.cache/huggingface/hub/models--Xylolabs--DeepSeek-V4.1-Flash-1214-Uncensored-MLX-3bit/snapshots/caf5e23b97c2650b9d471321c9454cbbe4d2f3b3",
    );
    if !real_dir.join("tokenizer.json").is_file() {
        return;
    }
    let fmt = ChatFormatter::load(&real_dir, "deepseek_v41_text", vec![1]).expect("load v41 formatter");
    assert_eq!(fmt.template_name(), "deepseek_v41");
    assert!(fmt.is_eos(1));

    // 1. Thinking mode rendering (budget=75 for high)
    let turns = vec![
        ChatTurn {
            role: "system".into(),
            content: "You are concise.".into(),
            reasoning: String::new(),
        },
        ChatTurn {
            role: "user".into(),
            content: "What is 2+2?".into(),
            reasoning: String::new(),
        },
    ];
    let (ids_hi, mut stream) = fmt.render(&turns, "high").expect("render high");
    let rendered_hi = fmt.tokenizer().decode(&ids_hi, false).unwrap();
    assert!(rendered_hi.contains("<｜begin▁of▁sentence｜>"));
    assert!(rendered_hi.contains("<｜System｜>Reasoning Effort: 75"));
    assert!(rendered_hi.contains("You are concise."));
    assert!(rendered_hi.contains("<｜User｜>What is 2+2?<｜Assistant｜><think>"));

    // 2. Chat mode rendering (effort=none -> </think> transition, no Reasoning Effort)
    let (ids_off, _) = fmt.render(&turns, "none").expect("render none");
    let rendered_off = fmt.tokenizer().decode(&ids_off, false).unwrap();
    assert!(!rendered_off.contains("Reasoning Effort:"));
    assert!(rendered_off.contains("<｜User｜>What is 2+2?<｜Assistant｜></think>"));

    // 3. Streaming parser splits <think>...</think> AND <｜DSML｜ calls> tool calls!
    let synthetic_reply = "Let me check.\n</think>Calling weather now.\n\n\
        <｜DSML｜ calls>\n\
        <｜DSML｜ invoke name=\"get_weather\">\n\
        <｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n\
        <｜DSML｜ parameter name=\"days\" string=\"false\">3</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n\
        </｜DSML｜ calls>";
    let reply_ids = fmt
        .tokenizer()
        .encode(synthetic_reply, false)
        .unwrap()
        .get_ids()
        .to_vec();
    let mut thinking = String::new();
    let mut text = String::new();
    let mut calls = Vec::new();
    for id in reply_ids {
        for d in stream.push_token(&fmt, id).unwrap() {
            match d {
                ChatDelta::Thinking(s) => thinking.push_str(&s),
                ChatDelta::Text(s) => text.push_str(&s),
                ChatDelta::ToolCall { name, arguments_json } => calls.push((name, arguments_json)),
            }
        }
    }
    for d in stream.finish(&fmt).unwrap() {
        match d {
            ChatDelta::Thinking(s) => thinking.push_str(&s),
            ChatDelta::Text(s) => text.push_str(&s),
            ChatDelta::ToolCall { name, arguments_json } => calls.push((name, arguments_json)),
        }
    }
    assert_eq!(thinking.trim(), "Let me check.");
    assert_eq!(text.trim(), "Calling weather now.");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "get_weather");
    let args: Value = serde_json::from_str(&calls[0].1).unwrap();
    assert_eq!(args["city"], "Paris");
    assert_eq!(args["days"], 3);
}

#[test]
fn deepseek_v41_prefix_cache_snapshot_restore_and_clone_live() {
    use inferrax::scheduler::{Scheduler, SchedulerOptions};

    let dir = fresh_dir("v41_prefix");
    build_synthetic_v41(&dir, true);

    let mut c = unsafe { Checkpoint::open(&dir) }.expect("open v41 prefix");
    c.set_kv_cache(KvCacheMode::Fp16);

    let shared_prefix: Vec<u32> = vec![4, 11, 19, 27, 35, 42, 7, 15, 23, 31];
    let p1: Vec<u32> = shared_prefix.iter().copied().chain([5, 6]).collect();
    let p2: Vec<u32> = shared_prefix.iter().copied().chain([9, 10]).collect();

    // Run reference decode without prefix cache
    let mut ref_dec = c.decoder_with_max_model_len(Some(128)).expect("ref dec");
    let mut ref_toks = Vec::new();
    let mut tok = ref_dec.greedy(&p2).expect("ref p2");
    ref_toks.push(tok);
    for _ in 0..5 {
        tok = ref_dec.greedy(&[tok]).expect("ref step");
        ref_toks.push(tok);
    }

    // Run through Scheduler with prefix cache enabled (p1 populates checkpoint at shared_prefix.len(),
    // p2 hits shared_prefix via snapshot/clone_live!)
    let mut sched = Scheduler::with_options(
        &c,
        None,
        SchedulerOptions {
            max_sequences: 2,
            token_budget: 256,
            lookahead: 0,
            max_model_len: Some(128),
            prefix_cache_entries: 4,
        },
    )
    .expect("scheduler");

    let _ = sched
        .submit_with_checkpoints("r1", p1, 4, &[shared_prefix.len()])
        .expect("submit r1");
    while !sched.is_empty() {
        for ev in sched.tick().expect("tick r1") {
            assert!(ev.error.is_none(), "r1 err: {:?}", ev.error);
        }
    }
    let cached = sched
        .submit_with_checkpoints("r2", p2, 6, &[shared_prefix.len()])
        .expect("submit r2");
    assert_eq!(
        cached.cached_tokens,
        shared_prefix.len(),
        "r2 must hit PrefixCache at shared_prefix boundary"
    );
    let mut got = Vec::new();
    while !sched.is_empty() {
        for ev in sched.tick().expect("tick r2") {
            assert!(ev.error.is_none(), "r2 err: {:?}", ev.error);
            if ev.id == "r2" {
                if let Some(t) = ev.token {
                    got.push(t);
                }
            }
        }
    }
    assert_eq!(got, ref_toks, "PrefixCache snapshot/clone must preserve exact DeepSeek-V4.1 tokens");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_nax_attention_and_indexer_oracle_parity() {
    // Production head_dim=512, n_heads=16, rope_dim=64, idx_dim=128 with count=20 and FP16 KV:
    // Directly exercises Metal 4.1 NAX `ds_v41_sparse_attn_nax` AND `ds_idx_score_nax` (and SIMT
    // fallback under EMLX_METAL_VERSION=3) against the exact CPU oracle!
    let dir = fresh_dir("v41_nax_attn_idx");
    build_synthetic_v41_full(&dir, false, 128, 64, 16, 512, 64, 128);
    let tokens: Vec<u32> = (0..20).map(|i| (i * 7 + 5) % 64).collect();

    let c_ref = unsafe { Checkpoint::open(&dir) }.expect("open nax ref");
    let cpu_logits = oracle::forward_v41_cpu(&c_ref, &tokens).expect("cpu oracle");
    let cpu_next = greedy_token(&cpu_logits).expect("cpu greedy");

    for kv_mode in [KvCacheMode::Fp32, KvCacheMode::Fp16, KvCacheMode::Int8] {
        let mut c = unsafe { Checkpoint::open(&dir) }.expect("open nax gpu");
        c.set_shared_cache_bytes(256 << 20);
        c.set_kv_cache(kv_mode);

        let mut dec_pre = c.decoder_with_max_model_len(Some(128)).expect("nax prefill dec");
        let pre_logits = dec_pre.prefill(&tokens).expect("nax prefill");

        // Chunked prefill (10 + 10) exercises NAX reading BOTH cached win_kv/comp_kv AND new_win_kv!
        let mut dec_chunk = c.decoder_with_max_model_len(Some(128)).expect("nax chunk dec");
        let _ = dec_chunk.prefill(&tokens[..10]).expect("nax chunk 0");
        let chunk_logits = dec_chunk.prefill(&tokens[10..]).expect("nax chunk 1");

        let mut dec_step = c.decoder_with_max_model_len(Some(128)).expect("nax step dec");
        let mut step_logits = Vec::new();
        for &tok in &tokens {
            step_logits = dec_step.step(tok).expect("nax step");
        }

        let pre_err = pre_logits
            .iter()
            .zip(&cpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let chunk_err = chunk_logits
            .iter()
            .zip(&cpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let step_err = step_logits
            .iter()
            .zip(&cpu_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let pre_vs_step = pre_logits
            .iter()
            .zip(&step_logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let tol = match kv_mode {
            KvCacheMode::Fp32 => 1.5e-2,
            KvCacheMode::Fp16 => 2e-2,
            KvCacheMode::Int8 => 5e-2,
        };
        assert!(
            pre_err < tol,
            "V4.1 NAX attn+idx prefill vs CPU oracle ({kv_mode:?}): max_err={pre_err} >= {tol}"
        );
        assert!(
            chunk_err < tol,
            "V4.1 NAX attn+idx chunked prefill vs CPU oracle ({kv_mode:?}): max_err={chunk_err} >= {tol}"
        );
        let dot: f64 = step_logits.iter().zip(&cpu_logits).map(|(&a, &b)| (a as f64) * (b as f64)).sum();
        let na: f64 = step_logits.iter().map(|&a| (a as f64) * (a as f64)).sum::<f64>().sqrt();
        let nb: f64 = cpu_logits.iter().map(|&b| (b as f64) * (b as f64)).sum::<f64>().sqrt();
        let cos = dot / (na * nb);
        if kv_mode != KvCacheMode::Int8 {
            assert!(
                step_err < tol,
                "V4.1 SIMT step vs CPU oracle ({kv_mode:?}): max_err={step_err} >= {tol}"
            );
            assert!(
                pre_vs_step < tol,
                "V4.1 NAX prefill vs SIMT step ({kv_mode:?}): max_diff={pre_vs_step} >= {tol}"
            );
        } else {
            // 20 sequential INT8 window-KV steps can cross a discrete synthetic MoE/indexer tie;
            // verify high cosine fidelity & exact greedy token parity alongside < 0.05 chunked prefill!
            assert!(
                cos > 0.98,
                "V4.1 SIMT step vs CPU oracle (Int8): cos={cos:.6} <= 0.98 (max_err={step_err})"
            );
        }
        assert_eq!(
            greedy_token(&pre_logits).unwrap(),
            cpu_next,
            "V4.1 NAX greedy token mismatch ({kv_mode:?})"
        );
        assert_eq!(
            greedy_token(&chunk_logits).unwrap(),
            cpu_next,
            "V4.1 NAX chunked greedy token mismatch ({kv_mode:?})"
        );
        assert_eq!(
            greedy_token(&step_logits).unwrap(),
            cpu_next,
            "V4.1 SIMT step greedy token mismatch ({kv_mode:?})"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deepseek_v41_idx_score_non_mult4_and_cand_block_step_parity() {
    // Directly exercises `ds_idx_score` fast path (`idx_dim = 128`) at `count = 1`
    // across non-multiple-of-4 `clen` values (`clen = 5, 6, 7, 9, 10, 11`) AND
    // `cand_block_size = 2` (so `cand_mask` flips inside a 4-key simdgroup!) where
    // a divergent threadgroup_barrier would hang or read uninitialized `tg_w`!
    let dir = fresh_dir("v41_idx_non_mult4");
    build_synthetic_v41_full(&dir, false, 128, 64, 4, 64, 16, 128);
    // 11 tokens: ratio=1 layers (L4 candidate source + L5 uses_candidates with cand_block_size=2)
    // hit clen = 5, 6, 7, 8, 9, 10, 11 (all > idx_topk=4 and > cand_topk_blocks*cand_block_size=4)!
    let tokens: Vec<u32> = (0..11).map(|i| (i * 9 + 1) % 64).collect();

    let c_ref = unsafe { Checkpoint::open(&dir) }.expect("open idx ref");
    let mut cpu_by_len = Vec::new();
    for len in [5usize, 6, 7, 9, 10, 11] {
        cpu_by_len.push((len, oracle::forward_v41_cpu(&c_ref, &tokens[..len]).expect("cpu oracle")));
    }

    for kv_mode in [KvCacheMode::Fp32, KvCacheMode::Fp16] {
        let mut c = unsafe { Checkpoint::open(&dir) }.expect("open idx gpu");
        c.set_shared_cache_bytes(256 << 20);
        c.set_kv_cache(kv_mode);

        let mut dec = c.decoder_with_max_model_len(Some(128)).expect("idx step dec");
        let mut check_idx = 0usize;
        for (i, &tok) in tokens.iter().enumerate() {
            let logits = dec.step(tok).expect("idx step");
            let len = i + 1;
            if check_idx < cpu_by_len.len() && cpu_by_len[check_idx].0 == len {
                let cpu_l = &cpu_by_len[check_idx].1;
                let max_err = logits
                    .iter()
                    .zip(cpu_l)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let tol = if kv_mode == KvCacheMode::Fp32 { 5e-3 } else { 1.5e-2 };
                assert!(
                    max_err < tol,
                    "ds_idx_score count=1 idx_dim=128 clen={len} ({kv_mode:?}): max_err={max_err} >= {tol}"
                );
                assert_eq!(
                    greedy_token(&logits).unwrap(),
                    greedy_token(cpu_l).unwrap(),
                    "ds_idx_score count=1 clen={len} greedy mismatch ({kv_mode:?})"
                );
                check_idx += 1;
            }
        }
    }

    // Also verify DeepSeekV41Config::parse rejects fixed-Metal-bound violations cleanly!
    let bad_dir = fresh_dir("v41_bad_bounds");
    build_synthetic_v41(&bad_dir, false);
    let mut cfg_val: Value =
        serde_json::from_str(&fs::read_to_string(bad_dir.join("config.json")).unwrap()).unwrap();
    if let Some(tc) = cfg_val.get_mut("text_config").and_then(Value::as_object_mut) {
        tc.insert("n_routed_experts".into(), json!(513));
    } else {
        cfg_val["n_routed_experts"] = json!(513);
    }
    fs::write(bad_dir.join("config.json"), serde_json::to_string(&cfg_val).unwrap()).unwrap();
    let bad_c = unsafe { Checkpoint::open(&bad_dir) }.expect("open bad bounds");
    assert!(
        bad_c.decoder_with_max_model_len(Some(128)).is_err(),
        "DeepSeekV41Config::parse must reject n_routed_experts > 512"
    );

    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&bad_dir);
}

#[test]
fn deepseek_v41_single_pass_nax_u3_prefill_and_prime_parity() {
    // dim=256, inter=256, 260 tokens (>= 256 -> triggers `prefill_single_pass`!):
    // Directly exercises Metal 4.1 NAX 3-bit affine GEMM (`ds_prefill_u3_{w13,w2}_nax_{64,16}`),
    // deterministic zero-atomic `ds_prefill_scatter_add`, Metal 3.2 SIMT fallback under
    // `EMLX_METAL_VERSION=3`, zero-IO Prompt-Histogram Top-K `ExpertCache` priming,
    // GPU-direct MTP seeding, and post-prefill fused rollback+seed+draft parity!
    let dir = fresh_dir("v41_sp_nax_u3");
    build_synthetic_v41_shaped(&dir, true, 256, 256);
    let tokens: Vec<u32> = (0..260).map(|i| ((i * 13 + 7) % 64) as u32).collect();

    // Reference exact CPU oracle on all 260 tokens
    let c_ref = unsafe { Checkpoint::open(&dir) }.expect("open sp ref");
    let cpu_logits = oracle::forward_v41_cpu(&c_ref, &tokens).expect("cpu oracle 260");
    let cpu_next = greedy_token(&cpu_logits).expect("cpu greedy 260");

    // 1. Single-pass prefill with slabbed ExpertCache + MTP enabled
    let mut c = unsafe { Checkpoint::open(&dir) }.expect("open sp gpu");
    c.set_shared_cache_bytes(256 << 20);
    c.set_expert_cache_bytes(256 << 20).expect("set sp expert cache");
    c.set_kv_cache(KvCacheMode::Fp16);

    let mut dec_sp = c.decoder_with_max_model_len(Some(512)).expect("decoder sp");
    dec_sp.enable_mtp().expect("enable mtp on sp");
    let sp_logits = dec_sp.prefill(&tokens).expect("single-pass prefill");

    let max_err = sp_logits
        .iter()
        .zip(&cpu_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 2.5e-2,
        "V4.1 single-pass NAX 3-bit prefill vs CPU oracle (260 tok): max_err={max_err}"
    );
    assert_eq!(
        greedy_token(&sp_logits).unwrap(),
        cpu_next,
        "V4.1 single-pass prefill greedy token mismatch vs CPU oracle"
    );

    // Verify single-pass prefill reported SSD reads AND zero-IO primed ExpertCache!
    let stats = c.expert_stats().expect("expert stats after sp");
    assert!(stats.bytes_read > 0, "single-pass prefill must account bytes_read");
    assert!(
        stats.resident_bytes > 0,
        "single-pass prefill must zero-IO prime hot experts into ExpertCache"
    );

    // 2. Compare post-prefill speculative MTP decode (fused rollback+seed+draft) vs
    //    reference sequential greedy decode for 10 tokens!
    let mut c_ord = unsafe { Checkpoint::open(&dir) }.expect("open sp ord");
    c_ord.set_shared_cache_bytes(256 << 20);
    c_ord.set_expert_cache_bytes(256 << 20).expect("set ord expert cache");
    c_ord.set_kv_cache(KvCacheMode::Fp16);
    let mut dec_ord = c_ord.decoder_with_max_model_len(Some(512)).expect("decoder ord");
    let ord_first = greedy_token(&dec_ord.prefill(&tokens).expect("ord prefill")).unwrap();
    assert_eq!(ord_first, cpu_next);

    let mut ord_seq = vec![ord_first];
    for _ in 0..9 {
        let next = dec_ord.greedy(&[*ord_seq.last().unwrap()]).expect("ord greedy");
        ord_seq.push(next);
    }

    let mut sp_seq = vec![greedy_token(&sp_logits).unwrap()];
    while sp_seq.len() < ord_seq.len() {
        let cur = *sp_seq.last().unwrap();
        let drafts = dec_sp.propose_mtp(cur, 4).expect("sp propose_mtp");
        let emitted = dec_sp.verify_greedy(cur, &drafts).expect("sp verify_greedy");
        for tok in emitted {
            if sp_seq.len() < ord_seq.len() {
                sp_seq.push(tok);
            }
        }
    }
    assert_eq!(
        sp_seq, ord_seq,
        "V4.1 post-single-pass-prefill MTP decode must match ordinary greedy bit-for-bit"
    );

    let _ = fs::remove_dir_all(&dir);
}
