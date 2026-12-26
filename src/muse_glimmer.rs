//! Muse Glimmer (1.0 / 1.5 / text-only) dense transformer decoder built directly
//! on `inferrax`'s shared modular Metal 4.1/3.2 primitives (`crate::ops`).
//!
//! Supports all Muse Glimmer generation checkpoints and quantization layouts:
//! - Official Hugging Face (`model.language_model.*` + `lm_head`): BF16 (`Muse-Glimmer-30B`,
//!   `Muse-Glimmer-1.5-30B`), Meta `fractional_q4` INT4 (`Muse-Glimmer-1.5-30B-INT4`), and
//!   NVIDIA ModelOpt NVFP4 (`Muse-Glimmer-1.5-30B-NVFP4`).
//! - MLX / community quants (`language_model.model.*` + `language_model.lm_head`): 4/5/6/8-bit
//!   & mixed-precision affine (`oQ4e`, `oQ6e`, `oQ3h`, `MLX-4bit` BF16 & F16 scales/biases).
//! - Standalone text exports (`model.*` + `lm_head`, `model_type: "muse_glimmer_text"`).
//! - On-load `--quant` re-quantization, FP16 & INT8 KV caches, bounded shared-memory streaming
//!   (`0 B` swap), prefix caching (`snapshot_prompt`, `restore_prompt_snapshot`, `clone_live`),
//!   and full DFlash2 target tap capture + linear & branching-tree verification.

use crate::checkpoint::{Checkpoint, KvCacheMode};
use crate::linear::{BufferSnapshot, Linear, NativeProjection, Packed, all_finite};
use crate::ops::{
    OpsAttnParams, OpsBuf, OpsBuffer, OpsTape, OpsTreeKvLayerItem, OpsTreeKvParams, OpsTreeMeta,
};
use serde_json::Value;
use std::ffi::c_void;

/// Maximum tokens per chunked prefill GPU submission (caps scratch to ~215 MiB on 30B).
const PREFILL_CHUNK: usize = 512;
/// Maximum trailing prompt tokens captured for DFlash2 context (matches 2048-token draft window).
const DFLASH_CAPTURE_TAIL: usize = 2048;
/// Initial per-layer KV allocation for full (global) attention layers.
const INITIAL_GLOBAL_KV_CAP: usize = 256;
/// Maximum speculative batch / tree verification window (`<= 16` tokens).
pub(crate) const MAX_VERIFY_TOKENS: usize = 16;

#[derive(Clone, Debug)]
pub(crate) struct MuseGlimmerConfig {
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
    pub(crate) num_layers: usize,
    pub(crate) nq: usize,
    pub(crate) nk: usize,
    pub(crate) head_dim: usize,
    pub(crate) vocab: usize,
    pub(crate) unpadded_vocab: usize,
    pub(crate) max_pos: usize,
    pub(crate) sliding_window: usize,
    pub(crate) rms_norm_eps: f32,
    pub(crate) post_norm_eps: f32,
    pub(crate) qk_scale_factor: f32,
    pub(crate) output_multiplier: f32,
    pub(crate) final_logit_softcap: f32,
    pub(crate) normalize_tok_embeddings: bool,
    pub(crate) layer_is_sliding: Vec<bool>,
    pub(crate) layer_rope_theta: Vec<f32>,
    pub(crate) prefix: &'static str,
    pub(crate) head_base: &'static str,
}

impl MuseGlimmerConfig {
    pub(crate) fn from_checkpoint(c: &Checkpoint) -> Result<Self, String> {
        let cfg = c.text();
        let req_usize = |key: &str| -> Result<usize, String> {
            cfg.get(key)
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| format!("muse_glimmer config missing or invalid {key}"))
        };
        let hidden = req_usize("hidden_size")?;
        let inter = req_usize("intermediate_size")?;
        let num_layers = req_usize("num_hidden_layers")?;
        let nq = req_usize("num_attention_heads")?;
        let nk = cfg
            .get("num_key_value_heads")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(nq);
        let head_dim = cfg
            .get("head_dim")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(hidden / nq);
        let vocab = req_usize("vocab_size")?;
        let unpadded_vocab = c.unpadded_vocab_size().min(vocab);
        let max_pos = cfg
            .get("max_position_embeddings")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(1_048_576);
        let sliding_window = cfg
            .get("sliding_window")
            .and_then(Value::as_u64)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .unwrap_or(2048);

        if !hidden.is_multiple_of(4) || !inter.is_multiple_of(4) {
            return Err(format!(
                "muse_glimmer hidden_size ({hidden}) and intermediate_size ({inter}) must be multiples of 4"
            ));
        }
        if nq == 0 || nk == 0 || !nq.is_multiple_of(nk) {
            return Err(format!(
                "muse_glimmer num_attention_heads ({nq}) must be divisible by num_key_value_heads ({nk})"
            ));
        }
        if head_dim == 0 || head_dim > 128 || !head_dim.is_multiple_of(4) {
            return Err(format!(
                "muse_glimmer unsupported head_dim {head_dim} (expected multiple of 4 in 4..=128)"
            ));
        }

        let rms_norm_eps = cfg
            .get("rms_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-5) as f32;
        let post_norm_eps = cfg
            .get("post_norm_eps")
            .and_then(Value::as_f64)
            .unwrap_or(1e-8) as f32;
        let qk_scale_factor = cfg
            .get("qk_scale_factor")
            .and_then(Value::as_f64)
            .unwrap_or(3.87) as f32;
        let output_multiplier = cfg
            .get("output_multiplier")
            .and_then(Value::as_f64)
            .unwrap_or(0.196_116_135_138_184_04) as f32;
        let final_logit_softcap = match cfg.get("final_logit_softcapping") {
            Some(Value::Null) => 0.0,
            Some(v) => v.as_f64().unwrap_or(20.0) as f32,
            None => 20.0,
        };
        let normalize_tok_embeddings = cfg
            .get("normalize_tok_embeddings")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        if !rms_norm_eps.is_finite()
            || rms_norm_eps <= 0.0
            || !post_norm_eps.is_finite()
            || post_norm_eps <= 0.0
            || !qk_scale_factor.is_finite()
            || !output_multiplier.is_finite()
            || !final_logit_softcap.is_finite()
            || final_logit_softcap < 0.0
        {
            return Err("muse_glimmer config contains invalid non-finite hyperparameter".into());
        }

        // Layer types: explicit `layer_types` array, or default every 4th layer from the end is full.
        let layer_is_sliding: Vec<bool> = if let Some(arr) = cfg.get("layer_types").and_then(Value::as_array) {
            if arr.len() != num_layers {
                return Err(format!(
                    "muse_glimmer layer_types length {} != num_hidden_layers {}",
                    arr.len(),
                    num_layers
                ));
            }
            arr.iter()
                .map(|v| match v.as_str() {
                    Some("sliding_attention") => Ok(true),
                    Some("full_attention") => Ok(false),
                    other => Err(format!("muse_glimmer unsupported layer_type: {other:?}")),
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            (0..num_layers)
                .map(|i| (num_layers - 1 - i) % 4 != 0)
                .collect()
        };

        // Per-layer RoPE theta (`0.0` = NoPE for full_attention layers!).
        let default_theta = cfg
            .get("rope_parameters")
            .and_then(|r| r.get("rope_theta"))
            .or_else(|| cfg.get("rope_theta"))
            .and_then(Value::as_f64)
            .unwrap_or(500_000.0) as f32;
        let layer_rope_theta: Vec<f32> = if let Some(arr) = cfg.get("layer_rope_theta").and_then(Value::as_array) {
            if arr.len() != num_layers {
                return Err(format!(
                    "muse_glimmer layer_rope_theta length {} != num_hidden_layers {}",
                    arr.len(),
                    num_layers
                ));
            }
            arr.iter()
                .map(|v| {
                    let th = v.as_f64().unwrap_or(0.0) as f32;
                    if !th.is_finite() || th < 0.0 {
                        return Err(format!("muse_glimmer invalid layer_rope_theta entry: {v}"));
                    }
                    Ok(th)
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            layer_is_sliding
                .iter()
                .map(|&sl| if sl { default_theta } else { 0.0 })
                .collect()
        };

        // Detect tensor prefix across official HF, MLX, and standalone text checkpoints.
        let (prefix, default_head) = if c.has_matrix("model.language_model.embed_tokens") {
            ("model.language_model", "lm_head")
        } else if c.has_matrix("language_model.model.embed_tokens") {
            ("language_model.model", "language_model.lm_head")
        } else if c.has_matrix("model.embed_tokens") {
            ("model", "lm_head")
        } else {
            return Err("muse_glimmer checkpoint missing embed_tokens tensor".into());
        };

        let tie = cfg
            .get("tie_word_embeddings")
            .or_else(|| c.config.get("tie_word_embeddings"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let head_base = if !tie && c.has_matrix(default_head) {
            default_head
        } else if !tie && c.has_matrix("lm_head") {
            "lm_head"
        } else if !tie && c.has_matrix("language_model.lm_head") {
            "language_model.lm_head"
        } else if prefix == "model.language_model" {
            "model.language_model.embed_tokens"
        } else if prefix == "language_model.model" {
            "language_model.model.embed_tokens"
        } else {
            "model.embed_tokens"
        };

        Ok(Self {
            hidden,
            inter,
            num_layers,
            nq,
            nk,
            head_dim,
            vocab,
            unpadded_vocab,
            max_pos,
            sliding_window,
            rms_norm_eps,
            post_norm_eps,
            qk_scale_factor,
            output_multiplier,
            final_logit_softcap,
            normalize_tok_embeddings,
            layer_is_sliding,
            layer_rope_theta,
            prefix,
            head_base,
        })
    }

    pub(crate) fn embed_base(&self) -> String {
        format!("{}.embed_tokens", self.prefix)
    }

    pub(crate) fn layer_prefix(&self, layer: usize) -> String {
        format!("{}.layers.{layer}", self.prefix)
    }
}

#[derive(Clone, Copy)]
struct LayerProjs {
    q: NativeProjection,
    k: NativeProjection,
    v: NativeProjection,
    gate: NativeProjection,
    o: NativeProjection,
    mlp_gate: NativeProjection,
    mlp_up: NativeProjection,
    mlp_down: NativeProjection,
}

struct LayerWeights {
    input_norm: OpsBuffer,
    post_attn_norm: OpsBuffer,
    pre_ffn_norm: OpsBuffer,
    post_ffn_norm: OpsBuffer,
    /// `Some` when all 8 projections are resident in `Checkpoint`'s shared cache;
    /// `None` when bounded-residency streaming packs this layer transiently.
    projs: Option<LayerProjs>,
}

struct LayerKvCache {
    is_sliding: bool,
    sliding_window: usize,
    nk: usize,
    hd: usize,
    kv_cap: usize,
    kv_int8: bool,
    k: OpsBuffer,
    v: OpsBuffer,
    ks: Option<OpsBuffer>,
    vs: Option<OpsBuffer>,
}

impl LayerKvCache {
    fn new(
        gpu: &Linear,
        is_sliding: bool,
        sliding_window: usize,
        nk: usize,
        hd: usize,
        kv_cap: usize,
        kv_int8: bool,
    ) -> Result<Self, String> {
        let eb = if kv_int8 { 1usize } else { 2usize };
        let kv_bytes = kv_cap
            .checked_mul(nk)
            .and_then(|n| n.checked_mul(hd))
            .and_then(|n| n.checked_mul(eb))
            .ok_or("muse_glimmer KV cache size overflow")?;
        let k = OpsBuffer::new(gpu, kv_bytes, false)?;
        let v = OpsBuffer::new(gpu, kv_bytes, false)?;
        let (ks, vs) = if kv_int8 {
            let s_bytes = kv_cap * nk * 2;
            (
                Some(OpsBuffer::new(gpu, s_bytes, false)?),
                Some(OpsBuffer::new(gpu, s_bytes, false)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            is_sliding,
            sliding_window,
            nk,
            hd,
            kv_cap,
            kv_int8,
            k,
            v,
            ks,
            vs,
        })
    }

    fn ensure_cap(&mut self, gpu: &Linear, need: usize, valid_pos: usize) -> Result<bool, String> {
        if self.is_sliding || need <= self.kv_cap {
            return Ok(false);
        }
        let mut new_cap = self.kv_cap.max(INITIAL_GLOBAL_KV_CAP);
        while new_cap < need {
            new_cap = new_cap
                .checked_mul(2)
                .ok_or("muse_glimmer global KV capacity overflow")?;
        }
        let eb = if self.kv_int8 { 1usize } else { 2usize };
        let new_bytes = new_cap * self.nk * self.hd * eb;
        let new_k = OpsBuffer::new(gpu, new_bytes, false)?;
        let new_v = OpsBuffer::new(gpu, new_bytes, false)?;
        let (new_ks, new_vs) = if self.kv_int8 {
            let s_bytes = new_cap * self.nk * 2;
            (
                Some(OpsBuffer::new(gpu, s_bytes, false)?),
                Some(OpsBuffer::new(gpu, s_bytes, false)?),
            )
        } else {
            (None, None)
        };
        let copy_rows = valid_pos.min(self.kv_cap);
        if copy_rows > 0 {
            let mut tape = OpsTape::default();
            let copy_kv = copy_rows * self.nk * self.hd * eb;
            tape.copy_buf(self.k.as_buf(), new_k.as_buf(), copy_kv);
            tape.copy_buf(self.v.as_buf(), new_v.as_buf(), copy_kv);
            if self.kv_int8 {
                let copy_s = copy_rows * self.nk * 2;
                tape.copy_buf(self.ks.as_ref().unwrap().as_buf(), new_ks.as_ref().unwrap().as_buf(), copy_s);
                tape.copy_buf(self.vs.as_ref().unwrap().as_buf(), new_vs.as_ref().unwrap().as_buf(), copy_s);
            }
            tape.execute(gpu, &[])?;
        }
        self.k = new_k;
        self.v = new_v;
        self.ks = new_ks;
        self.vs = new_vs;
        self.kv_cap = new_cap;
        Ok(true)
    }

    fn raw_ptrs(&self, out: &mut Vec<*mut c_void>) {
        out.push(self.k.raw());
        out.push(self.v.raw());
        if let Some(ks) = &self.ks {
            out.push(ks.raw());
        }
        if let Some(vs) = &self.vs {
            out.push(vs.raw());
        }
    }
}

struct Scratch {
    cap: usize,
    splits_cap: usize,
    logits_rows: usize,
    x_in: OpsBuffer,
    x_cur: OpsBuffer,
    x_norm: OpsBuffer,
    branch_out: OpsBuffer,
    post_out: OpsBuffer,
    q: OpsBuffer,
    k: OpsBuffer,
    v: OpsBuffer,
    gate: OpsBuffer,
    attn_out: OpsBuffer,
    mlp_gate: OpsBuffer,
    mlp_up: OpsBuffer,
    x_h: OpsBuffer,
    x_sum: OpsBuffer,
    logits: OpsBuffer,
    win_ids: OpsBuffer,
    win_vals: OpsBuffer,
    part_ml: OpsBuffer,
    part_o: OpsBuffer,
    tree_meta: OpsBuffer,
}

impl Scratch {
    fn new(gpu: &Linear, cfg: &MuseGlimmerConfig, cap: usize, splits_cap: usize) -> Result<Self, String> {
        let h = cfg.hidden;
        let q_dim = cfg.nq * cfg.head_dim;
        let kv_dim = cfg.nk * cfg.head_dim;
        let inter = cfg.inter;
        let max_w = h.max(inter).max(q_dim);
        let n_tiles = cfg.unpadded_vocab.div_ceil(512).max(1);
        let logits_rows = MAX_VERIFY_TOKENS.min(cap.max(1));
        Ok(Self {
            cap,
            splits_cap,
            logits_rows,
            x_in: OpsBuffer::new(gpu, cap * h * 4, true)?,
            x_cur: OpsBuffer::new(gpu, cap * h * 4, false)?,
            x_norm: OpsBuffer::new(gpu, cap * h * 4, false)?,
            branch_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            post_out: OpsBuffer::new(gpu, cap * h * 4, false)?,
            q: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            k: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            v: OpsBuffer::new(gpu, cap * kv_dim * 4, false)?,
            gate: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            attn_out: OpsBuffer::new(gpu, cap * q_dim * 4, false)?,
            mlp_gate: OpsBuffer::new(gpu, cap * inter * 4, false)?,
            mlp_up: OpsBuffer::new(gpu, cap * inter * 4, false)?,
            x_h: OpsBuffer::new(gpu, cap * max_w * 2, false)?,
            x_sum: OpsBuffer::new(gpu, cap * max_w.div_ceil(64) * 4, false)?,
            logits: OpsBuffer::new(gpu, logits_rows * cfg.vocab * 4, true)?,
            win_ids: OpsBuffer::new(gpu, MAX_VERIFY_TOKENS * n_tiles * 4, true)?,
            win_vals: OpsBuffer::new(gpu, MAX_VERIFY_TOKENS * n_tiles * 4, true)?,
            part_ml: OpsBuffer::new(gpu, MAX_VERIFY_TOKENS * cfg.nq * splits_cap * 8, false)?,
            part_o: OpsBuffer::new(gpu, MAX_VERIFY_TOKENS * cfg.nq * splits_cap * cfg.head_dim * 4, false)?,
            tree_meta: OpsBuffer::new(gpu, std::mem::size_of::<OpsTreeMeta>().max(256), true)?,
        })
    }

    fn ensure_cap(&mut self, gpu: &Linear, cfg: &MuseGlimmerConfig, need: usize) -> Result<(), String> {
        if need <= self.cap {
            return Ok(());
        }
        let mut next = self.cap.max(MAX_VERIFY_TOKENS);
        while next < need {
            next = (next * 2).min(PREFILL_CHUNK.max(need));
        }
        *self = Self::new(gpu, cfg, next, self.splits_cap)?;
        Ok(())
    }

    fn ensure_splits(&mut self, gpu: &Linear, cfg: &MuseGlimmerConfig, need_splits: usize) -> Result<(), String> {
        if need_splits <= self.splits_cap {
            return Ok(());
        }
        let next = need_splits.next_power_of_two().min(128).max(need_splits);
        self.part_ml = OpsBuffer::new(gpu, MAX_VERIFY_TOKENS * cfg.nq * next * 8, false)?;
        self.part_o = OpsBuffer::new(gpu, MAX_VERIFY_TOKENS * cfg.nq * next * cfg.head_dim * 4, false)?;
        self.splits_cap = next;
        Ok(())
    }

    fn ensure_logits_rows(&mut self, gpu: &Linear, cfg: &MuseGlimmerConfig, need_rows: usize) -> Result<(), String> {
        if need_rows <= self.logits_rows {
            return Ok(());
        }
        let next = need_rows.min(MAX_VERIFY_TOKENS).max(1);
        self.logits = OpsBuffer::new(gpu, next * cfg.vocab * 4, true)?;
        self.logits_rows = next;
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct PendingTreeAccept {
    base_pos: usize,
    keep: usize,
    path: [u8; 16],
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ChunkMode {
    Advance,
    EmitLast { need_logits: bool },
    VerifyAll,
}

pub(crate) struct MuseGlimmerPromptSnap {
    pub(crate) pos: usize,
    kv_caps: Vec<usize>,
    bufs: BufferSnapshot,
}

pub(crate) struct MuseGlimmer {
    cfg: MuseGlimmerConfig,
    embed_base: String,
    embed_id: usize,
    layers: Vec<LayerWeights>,
    final_norm: OpsBuffer,
    lm_head: Option<NativeProjection>,
    kv: Vec<LayerKvCache>,
    kv_int8: bool,
    limit: usize,
    scratch: Scratch,
    taps: Option<OpsBuffer>,
    taps_count: usize,
    taps_cap: usize,
    tree_kv_tbl: OpsBuffer,
    tree_kv_dirty: bool,
    pending_tree_accept: Option<PendingTreeAccept>,
    tape: OpsTape,
    emb_scratch: Vec<f32>,
}

fn upload_f32_vec(gpu: &Linear, vals: &[f32]) -> Result<OpsBuffer, String> {
    let mut buf = OpsBuffer::new(gpu, vals.len() * 4, true)?;
    buf.as_mut_slice::<f32>(vals.len()).copy_from_slice(vals);
    Ok(buf)
}

fn det_kv_splits_needed(base_pos: usize, count: usize, sliding: usize) -> usize {
    let k_hi = base_pos + count;
    if sliding > 0 {
        let k_lo_min = (base_pos + 1).saturating_sub(sliding);
        let b0 = k_lo_min >> 7;
        let b1 = if k_hi > 0 { (k_hi - 1) >> 7 } else { 0 };
        (b1.saturating_sub(b0) + 1).max(1)
    } else if k_hi <= 256 {
        ((k_hi + 63) >> 6).max(1)
    } else if k_hi <= 8192 {
        4 + ((k_hi - 256 + 255) >> 8)
    } else if k_hi <= 32768 {
        35 + ((k_hi - 8192 + 511) >> 9)
    } else if k_hi <= 65536 {
        83 + ((k_hi - 32768 + 2047) >> 11)
    } else if k_hi <= 131_072 {
        99 + ((k_hi - 65536 + 4095) >> 12)
    } else if k_hi <= 524_288 {
        115 + ((k_hi - 131_072 + 65535) >> 16)
    } else {
        121 + ((k_hi - 524_288 + 262_143) >> 18)
    }
}

impl MuseGlimmer {
    pub(crate) fn new(c: &Checkpoint) -> Result<Self, String> {
        let cfg = MuseGlimmerConfig::from_checkpoint(c)?;
        let gpu = c.gpu()?;
        let embed_base = cfg.embed_base();
        let embed_id = c
            .matrix_entry_id(&embed_base)
            .ok_or_else(|| format!("missing embedding tensor for {embed_base}"))?;

        let mut layers = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let lp = cfg.layer_prefix(l);
            let load_norm = |suffix: &str| -> Result<OpsBuffer, String> {
                let name = format!("{lp}.{suffix}");
                let v = c.cached_values(&name)?;
                if v.len() != cfg.hidden {
                    return Err(format!("{name}: expected len {}, got {}", cfg.hidden, v.len()));
                }
                upload_f32_vec(gpu, &v)
            };
            let input_norm = load_norm("input_layernorm.weight")?;
            let post_attn_norm = load_norm("post_attention_layernorm.weight")?;
            let pre_ffn_norm = load_norm("pre_feedforward_layernorm.weight")?;
            let post_ffn_norm = load_norm("post_feedforward_layernorm.weight")?;

            let try_proj = |sub: &str| -> Result<Option<NativeProjection>, String> {
                let base = format!("{lp}.{sub}");
                let m = c.projection_matrix(&base, None)?;
                if m.packed.is_some() {
                    Ok(Some(NativeProjection::matrix(&m)?))
                } else {
                    Ok(None)
                }
            };
            let p_q = try_proj("self_attn.q_proj")?;
            let p_k = try_proj("self_attn.k_proj")?;
            let p_v = try_proj("self_attn.v_proj")?;
            let p_gate = try_proj("self_attn.gate_proj")?;
            let p_o = try_proj("self_attn.o_proj")?;
            let p_mg = try_proj("mlp.gate_proj")?;
            let p_mu = try_proj("mlp.up_proj")?;
            let p_md = try_proj("mlp.down_proj")?;

            let projs = match (p_q, p_k, p_v, p_gate, p_o, p_mg, p_mu, p_md) {
                (Some(q), Some(k), Some(v), Some(gate), Some(o), Some(mlp_gate), Some(mlp_up), Some(mlp_down)) => {
                    Some(LayerProjs { q, k, v, gate, o, mlp_gate, mlp_up, mlp_down })
                }
                _ => None,
            };
            layers.push(LayerWeights {
                input_norm,
                post_attn_norm,
                pre_ffn_norm,
                post_ffn_norm,
                projs,
            });
        }

        // Standard (non-centered) final RMSNorm with `output_multiplier` folded in linearly
        // so `lm_head(final_norm_scaled(x)) == lm_head(final_norm(x)) * output_multiplier`,
        // leaving the shared target `lm_head` unmodified for DFlash2.
        let norm_name = format!("{}.norm.weight", cfg.prefix);
        let mut final_w = c.cached_values(&norm_name)?.into_owned();
        if final_w.len() != cfg.hidden {
            return Err(format!("{norm_name}: expected len {}, got {}", cfg.hidden, final_w.len()));
        }
        if cfg.output_multiplier != 1.0 {
            for v in &mut final_w {
                *v *= cfg.output_multiplier;
            }
        }
        let final_norm = upload_f32_vec(gpu, &final_w)?;

        let lm_head = {
            let m = c.projection_matrix(cfg.head_base, None)?;
            if m.rows != cfg.vocab || m.width != cfg.hidden {
                return Err(format!(
                    "{}: expected [{}, {}], got [{}, {}]",
                    cfg.head_base, cfg.vocab, cfg.hidden, m.rows, m.width
                ));
            }
            if m.packed.is_some() {
                Some(NativeProjection::matrix(&m)?)
            } else {
                None
            }
        };

        let kv_int8 = c.kv_cache() == KvCacheMode::Int8;
        // Sliding ring cap is a power of 2 >= sliding_window + PREFILL_CHUNK so neither
        // chunked prefill nor speculative verify rollback can overwrite live sliding entries.
        let sliding_kv_cap = (cfg.sliding_window + PREFILL_CHUNK)
            .next_power_of_two()
            .max(64);
        let global_init_cap = INITIAL_GLOBAL_KV_CAP.min(cfg.max_pos.next_power_of_two().max(64));

        let mut kv = Vec::with_capacity(cfg.num_layers);
        for l in 0..cfg.num_layers {
            let is_sliding = cfg.layer_is_sliding[l];
            let cap = if is_sliding { sliding_kv_cap } else { global_init_cap };
            kv.push(LayerKvCache::new(
                gpu,
                is_sliding,
                if is_sliding { cfg.sliding_window } else { 0 },
                cfg.nk,
                cfg.head_dim,
                cap,
                kv_int8,
            )?);
        }

        let scratch = Scratch::new(gpu, &cfg, MAX_VERIFY_TOKENS, 16)?;
        let tree_kv_tbl = OpsBuffer::new(
            gpu,
            cfg.num_layers.max(1) * std::mem::size_of::<OpsTreeKvLayerItem>(),
            true,
        )?;
        let limit = cfg.max_pos;

        let mut model = Self {
            cfg,
            embed_base,
            embed_id,
            layers,
            final_norm,
            lm_head,
            kv,
            kv_int8,
            limit,
            scratch,
            taps: None,
            taps_count: 0,
            taps_cap: 0,
            tree_kv_tbl,
            tree_kv_dirty: true,
            pending_tree_accept: None,
            tape: OpsTape::default(),
            emb_scratch: Vec::new(),
        };
        model.sync_tree_kv_table();
        Ok(model)
    }

    pub(crate) fn vocab_size(&self) -> usize {
        self.cfg.unpadded_vocab
    }

    pub(crate) fn context_limit(&self) -> usize {
        self.limit
    }

    pub(crate) fn set_context_limit(&mut self, limit: usize) {
        self.limit = limit.min(self.cfg.max_pos);
    }

    pub(crate) fn head_base(&self) -> &'static str {
        self.cfg.head_base
    }

    pub(crate) fn can_verify(&self) -> bool {
        true
    }

    fn sync_tree_kv_table(&mut self) {
        if !self.tree_kv_dirty {
            return;
        }
        let items = self.tree_kv_tbl.as_mut_slice::<OpsTreeKvLayerItem>(self.kv.len());
        for (dst, kv) in items.iter_mut().zip(&self.kv) {
            *dst = OpsTreeKvLayerItem {
                k_addr: kv.k.gpu_address(),
                v_addr: kv.v.gpu_address(),
                ks_addr: kv.ks.as_ref().map_or(0, OpsBuffer::gpu_address),
                vs_addr: kv.vs.as_ref().map_or(0, OpsBuffer::gpu_address),
                nk: kv.nk as u32,
                head_dim: kv.hd as u32,
                kv_cap: kv.kv_cap as u32,
                sliding: kv.sliding_window as u32,
            };
        }
        self.tree_kv_dirty = false;
    }

    fn encode_pending_tree_accept(&mut self, pta: PendingTreeAccept) {
        self.sync_tree_kv_table();
        let mut resident_bufs = Vec::with_capacity(self.kv.len() * 4);
        for kv in &self.kv {
            resident_bufs.push(kv.k.as_buf());
            resident_bufs.push(kv.v.as_buf());
            if let Some(ks) = &kv.ks {
                resident_bufs.push(ks.as_buf());
            }
            if let Some(vs) = &kv.vs {
                resident_bufs.push(vs.as_buf());
            }
        }
        let params = OpsTreeKvParams {
            base_pos: pta.base_pos as u32,
            keep: pta.keep as u32,
            nk: self.cfg.nk as u32,
            head_dim: self.cfg.head_dim as u32,
            kv_cap: 0,
            sliding: 0,
            kv_int8: u32::from(self.kv_int8),
            pad0: self.kv.len() as u32,
            path: pta.path,
        };
        self.tape.tree_accept_kv_batch(
            self.tree_kv_tbl.as_buf(),
            self.kv.len(),
            self.cfg.nk,
            params,
            &resident_bufs,
        );
    }

    fn flush_pending_tree_accept(&mut self, gpu: &Linear) -> Result<(), String> {
        if let Some(pta) = self.pending_tree_accept.take() {
            self.tape.clear();
            self.encode_pending_tree_accept(pta);
            self.tape.execute(gpu, &[])?;
            self.tape.clear();
        }
        Ok(())
    }

    fn ensure_kv_cap(&mut self, gpu: &Linear, need_pos: usize, valid_pos: usize) -> Result<(), String> {
        let needs_grow = self.kv.iter().any(|kv| !kv.is_sliding && need_pos > kv.kv_cap);
        if needs_grow {
            // Compact any deferred tree KV slots BEFORE copying KV caches into larger buffers!
            self.flush_pending_tree_accept(gpu)?;
            let mut grew = false;
            for kv in &mut self.kv {
                if kv.ensure_cap(gpu, need_pos, valid_pos)? {
                    grew = true;
                }
            }
            if grew {
                self.tree_kv_dirty = true;
            }
        }
        Ok(())
    }

    fn ensure_taps(&mut self, gpu: &Linear, n_taps: usize, rows: usize) -> Result<(), String> {
        if n_taps == 0 || rows == 0 {
            return Ok(());
        }
        if self.taps.is_some() && self.taps_count >= n_taps && self.taps_cap >= rows {
            return Ok(());
        }
        let cap_rows = rows.max(MAX_VERIFY_TOKENS);
        let bytes = n_taps
            .checked_mul(cap_rows)
            .and_then(|n| n.checked_mul(self.cfg.hidden))
            .and_then(|n| n.checked_mul(4))
            .ok_or("muse_glimmer taps buffer overflow")?;
        self.taps = Some(OpsBuffer::new(gpu, bytes, true)?);
        self.taps_count = n_taps;
        self.taps_cap = cap_rows;
        Ok(())
    }

    fn embed_tokens(&mut self, c: &Checkpoint, tokens: &[u32]) -> Result<(), String> {
        let h = self.cfg.hidden;
        let total = tokens.len() * h;
        self.emb_scratch.clear();
        self.emb_scratch.reserve(total);
        for &tok in tokens {
            c.row_into_by_id(self.embed_id, &self.embed_base, tok as usize, &mut self.emb_scratch)?;
        }
        if self.emb_scratch.len() != total || !all_finite(&self.emb_scratch) {
            return Err("non-finite muse_glimmer token embedding".into());
        }
        self.scratch.x_in.as_mut_slice::<f32>(total).copy_from_slice(&self.emb_scratch);
        Ok(())
    }

    fn load_transient_layer(&self, c: &Checkpoint, layer: usize) -> Result<(Vec<Packed>, LayerProjs), String> {
        let lp = self.cfg.layer_prefix(layer);
        let mut owned = Vec::with_capacity(8);
        let mut pack = |sub: &str| -> Result<NativeProjection, String> {
            let base = format!("{lp}.{sub}");
            let (pk, np) = c.pack_transient_projection(&base)?;
            owned.push(pk);
            Ok(np)
        };
        let q = pack("self_attn.q_proj")?;
        let k = pack("self_attn.k_proj")?;
        let v = pack("self_attn.v_proj")?;
        let gate = pack("self_attn.gate_proj")?;
        let o = pack("self_attn.o_proj")?;
        let mlp_gate = pack("mlp.gate_proj")?;
        let mlp_up = pack("mlp.up_proj")?;
        let mlp_down = pack("mlp.down_proj")?;
        Ok((owned, LayerProjs { q, k, v, gate, o, mlp_gate, mlp_up, mlp_down }))
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_layer(
        tape: &mut OpsTape,
        cfg: &MuseGlimmerConfig,
        lw: &LayerWeights,
        projs: &LayerProjs,
        kv: &LayerKvCache,
        scratch: &Scratch,
        taps_buf: Option<OpsBuf>,
        tap_slot: Option<usize>,
        capture_skip: usize,
        tree_buf: Option<OpsBuf>,
        layer_idx: usize,
        count: usize,
        base_pos: usize,
        kv_int8: bool,
    ) {
        let h = cfg.hidden;
        let q_dim = cfg.nq * cfg.head_dim;
        let inter = cfg.inter;
        let eps = cfg.rms_norm_eps;
        let post_eps = cfg.post_norm_eps;
        let theta = cfg.layer_rope_theta[layer_idx];
        let attn_scale = (cfg.head_dim as f32).sqrt().recip();

        // Use NAX prefill GEMMs only for chunked prefill (`count > MAX_VERIFY_TOKENS`),
        // keeping `count == 1` decode and `count <= 16` speculative verify on identical
        // FP32-accumulated paths for 100% bit-exact greedy parity.
        let use_nax_h = count > MAX_VERIFY_TOKENS && h >= 64 && h.is_multiple_of(64);
        let use_nax_q = count > MAX_VERIFY_TOKENS && q_dim >= 64 && q_dim.is_multiple_of(64);
        let use_nax_i = count > MAX_VERIFY_TOKENS && inter >= 64 && inter.is_multiple_of(64);

        // Always pass `(x_h, x_sum)` scratch: for `count > MAX_VERIFY_TOKENS` (`use_nax`),
        // `prep_half_sum` populates them for NAX prefill GEMMs; for `count <= MAX_VERIFY_TOKENS`,
        // `ops_encode_proj` uses them for hybrid NAX (Metal 4.1) and bit-exact `n2..n16` SIMT
        // batching (Metal 3.2), guaranteeing 100% bit-exact parity with `count == 1` decode.
        let xh = scratch.x_h.as_buf();
        let xs = scratch.x_sum.as_buf();

        // 0) DFlash2 target hidden-state tap capture BEFORE layer `layer_idx` runs
        //    (matches official SGLang `muse_glimmer.py` and llama.cpp `t_layer_inp[il]`:
        //    `target_layer_ids = [1, 13, 25, 37, 49]` captures the input entering layer `i`,
        //    i.e. post-layer `i - 1` = HF `hidden_states[i]`).
        if let (Some(tbuf), Some(ti)) = (taps_buf, tap_slot) {
            if capture_skip < count {
                let n_rows = count - capture_skip;
                let src_off = capture_skip * h * 4;
                let dst_off = ti * n_rows * h * 4;
                tape.copy_buf(
                    scratch.x_cur.at(src_off),
                    tbuf.at(dst_off),
                    n_rows * h * 4,
                );
            }
        }

        // 1) Centered input_layernorm: rms_norm(x_cur) * (1 + weight)
        tape.rms_norm(
            scratch.x_cur.as_buf(),
            None,
            Some(lw.input_norm.as_buf()),
            scratch.x_norm.as_buf(),
            count,
            h,
            eps,
            1.0,
        );
        if use_nax_h {
            tape.prep_half_sum(scratch.x_norm.as_buf(), xh, xs, count, h);
        }

        // 2) Q / K / V / Gate projections
        tape.project(projs.q, scratch.x_norm.as_buf(), xh, xs, scratch.q.as_buf(), count, use_nax_h);
        tape.project(projs.k, scratch.x_norm.as_buf(), xh, xs, scratch.k.as_buf(), count, use_nax_h);
        tape.project(projs.v, scratch.x_norm.as_buf(), xh, xs, scratch.v.as_buf(), count, use_nax_h);
        tape.project(projs.gate, scratch.x_norm.as_buf(), xh, xs, scratch.gate.as_buf(), count, use_nax_h);

        // 3) Scaleless QK-Norm (+ qk_scale_factor on Q) + NeoX RoPE (NoPE when theta == 0)
        tape.qk_norm_rope_ext(
            scratch.q.as_buf(),
            None,
            Some(cfg.qk_scale_factor),
            tree_buf,
            count,
            cfg.nq,
            cfg.head_dim,
            base_pos,
            eps,
            theta,
        );
        tape.qk_norm_rope_ext(
            scratch.k.as_buf(),
            None,
            Some(1.0),
            tree_buf,
            count,
            cfg.nk,
            cfg.head_dim,
            base_pos,
            eps,
            theta,
        );

        // 4) KV cache write + Attention with fused sigmoid(gate)
        let sliding = if kv.is_sliding { kv.sliding_window as u32 } else { 0u32 };
        let splits = if count <= MAX_VERIFY_TOKENS {
            scratch.splits_cap.min(128) as u32
        } else {
            1u32
        };
        let attn_p = OpsAttnParams {
            count: count as u32,
            base_pos: base_pos as u32,
            nq: cfg.nq as u32,
            nk: cfg.nk as u32,
            head_dim: cfg.head_dim as u32,
            kv_cap: kv.kv_cap as u32,
            sliding,
            d_rel: 0,
            rel_extent: 0,
            has_sink: 0,
            has_gate: 1,
            kv_int8: u32::from(kv_int8),
            scale: attn_scale,
            splits,
            k_clip_thresh: 0.0,
            v_norm_eps: 0.0,
        };
        tape.kv_write(
            scratch.k.as_buf(),
            scratch.v.as_buf(),
            kv.k.as_buf(),
            kv.v.as_buf(),
            kv.ks.as_ref().map(OpsBuffer::as_buf),
            kv.vs.as_ref().map(OpsBuffer::as_buf),
            attn_p,
        );
        tape.attn_flash_tree(
            scratch.q.as_buf(),
            kv.k.as_buf(),
            kv.v.as_buf(),
            kv.ks.as_ref().map(OpsBuffer::as_buf),
            kv.vs.as_ref().map(OpsBuffer::as_buf),
            None,
            None,
            None,
            Some(scratch.gate.as_buf()),
            scratch.attn_out.as_buf(),
            if count <= MAX_VERIFY_TOKENS { Some(scratch.part_ml.as_buf()) } else { None },
            if count <= MAX_VERIFY_TOKENS { Some(scratch.part_o.as_buf()) } else { None },
            tree_buf,
            attn_p,
        );

        // 5) o_proj
        if use_nax_q {
            tape.prep_half_sum(scratch.attn_out.as_buf(), xh, xs, count, q_dim);
        }
        tape.project(projs.o, scratch.attn_out.as_buf(), xh, xs, scratch.branch_out.as_buf(), count, use_nax_q);

        // 6) Centered post_attention_layernorm (post_norm_eps)
        tape.rms_norm(
            scratch.branch_out.as_buf(),
            None,
            Some(lw.post_attn_norm.as_buf()),
            scratch.post_out.as_buf(),
            count,
            h,
            post_eps,
            1.0,
        );

        // 7) Fused residual add (x_cur += post_out) + centered pre_feedforward_layernorm (rms_norm_eps)
        tape.rms_norm(
            scratch.post_out.as_buf(),
            Some(scratch.x_cur.as_buf()),
            Some(lw.pre_ffn_norm.as_buf()),
            scratch.x_norm.as_buf(),
            count,
            h,
            eps,
            1.0,
        );
        if use_nax_h {
            tape.prep_half_sum(scratch.x_norm.as_buf(), xh, xs, count, h);
        }

        // 8) SwiGLU MLP: gate_proj, up_proj -> swiglu_mul (in-place into mlp_gate) -> down_proj
        tape.project(projs.mlp_gate, scratch.x_norm.as_buf(), xh, xs, scratch.mlp_gate.as_buf(), count, use_nax_h);
        tape.project(projs.mlp_up, scratch.x_norm.as_buf(), xh, xs, scratch.mlp_up.as_buf(), count, use_nax_h);
        tape.swiglu_mul(
            scratch.mlp_gate.as_buf(),
            scratch.mlp_up.as_buf(),
            scratch.mlp_gate.as_buf(),
            count * inter,
        );
        if use_nax_i {
            tape.prep_half_sum(scratch.mlp_gate.as_buf(), xh, xs, count, inter);
        }
        tape.project(projs.mlp_down, scratch.mlp_gate.as_buf(), xh, xs, scratch.branch_out.as_buf(), count, use_nax_i);

        // 9) Centered post_feedforward_layernorm (post_norm_eps) + residual add
        tape.rms_norm(
            scratch.branch_out.as_buf(),
            None,
            Some(lw.post_ffn_norm.as_buf()),
            scratch.post_out.as_buf(),
            count,
            h,
            post_eps,
            1.0,
        );
        tape.add_resid(scratch.x_cur.as_buf(), scratch.post_out.as_buf(), count * h);
    }

    #[allow(clippy::too_many_arguments)]
    fn run_chunk_gpu(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        base_pos: usize,
        mode: ChunkMode,
        external_taps: Option<&[usize]>,
        capture_skip: usize,
        tree: Option<&OpsTreeMeta>,
    ) -> Result<(Vec<f32>, Vec<u32>, Vec<Vec<f32>>), String> {
        let count = tokens.len();
        if count == 0 {
            return Err("empty muse_glimmer chunk".into());
        }
        let gpu = c.gpu()?;
        self.scratch.ensure_cap(gpu, &self.cfg, count)?;
        if count <= MAX_VERIFY_TOKENS {
            let need_splits = self
                .kv
                .iter()
                .map(|kv| det_kv_splits_needed(base_pos, count, if kv.is_sliding { kv.sliding_window } else { 0 }))
                .max()
                .unwrap_or(1)
                .min(128);
            self.scratch.ensure_splits(gpu, &self.cfg, need_splits)?;
        }
        if mode == ChunkMode::VerifyAll {
            self.scratch.ensure_logits_rows(gpu, &self.cfg, count)?;
        }
        self.ensure_kv_cap(gpu, base_pos + count, base_pos)?;

        let n_taps = external_taps.map_or(0, |t| t.len());
        let n_cap_rows = if n_taps > 0 { count.saturating_sub(capture_skip) } else { 0 };
        if n_taps > 0 && n_cap_rows > 0 {
            self.ensure_taps(gpu, n_taps, n_cap_rows)?;
        }
        let taps_buf = if n_taps > 0 && n_cap_rows > 0 {
            self.taps.as_ref().map(OpsBuffer::as_buf)
        } else {
            None
        };

        let tree_buf = if let Some(tm) = tree {
            self.scratch.tree_meta.as_mut_slice::<OpsTreeMeta>(1)[0] = *tm;
            Some(self.scratch.tree_meta.as_buf())
        } else {
            None
        };

        self.embed_tokens(c, tokens)?;

        self.tape.clear();
        // Flush any deferred speculative tree KV compaction at the start of this command buffer.
        if let Some(pta) = self.pending_tree_accept.take() {
            self.encode_pending_tree_accept(pta);
        }

        let h = self.cfg.hidden;
        let eps = self.cfg.rms_norm_eps;

        // Scaleless MuseGlimmerTextNormedEmbedding: x / sqrt(mean(x^2) + rms_norm_eps).
        if self.cfg.normalize_tok_embeddings {
            self.tape.rms_norm(
                self.scratch.x_in.as_buf(),
                None,
                None,
                self.scratch.x_cur.as_buf(),
                count,
                h,
                eps,
                0.0,
            );
        } else {
            self.tape.copy_buf(
                self.scratch.x_in.as_buf(),
                self.scratch.x_cur.as_buf(),
                count * h * 4,
            );
        }

        for l in 0..self.cfg.num_layers {
            let tap_slot = external_taps.and_then(|ext| ext.iter().position(|&id| id == l));
            if let Some(projs) = self.layers[l].projs {
                Self::encode_layer(
                    &mut self.tape,
                    &self.cfg,
                    &self.layers[l],
                    &projs,
                    &self.kv[l],
                    &self.scratch,
                    taps_buf,
                    tap_slot,
                    capture_skip,
                    tree_buf,
                    l,
                    count,
                    base_pos,
                    self.kv_int8,
                );
            } else {
                // Bounded-residency layer streaming (`0 B` swap): execute prior tape, pack
                // only this layer transiently, run it on GPU, and release immediately.
                if !self.tape.is_empty() {
                    self.tape.execute(gpu, &[])?;
                    self.tape.clear();
                }
                let (_transient_owned, projs) = self.load_transient_layer(c, l)?;
                Self::encode_layer(
                    &mut self.tape,
                    &self.cfg,
                    &self.layers[l],
                    &projs,
                    &self.kv[l],
                    &self.scratch,
                    taps_buf,
                    tap_slot,
                    capture_skip,
                    tree_buf,
                    l,
                    count,
                    base_pos,
                    self.kv_int8,
                );
                self.tape.execute(gpu, &[])?;
                self.tape.clear();
            }
        }

        let n_tiles = self.cfg.unpadded_vocab.div_ceil(512).max(1);
        let encode_head = |tape: &mut OpsTape, lm_head: NativeProjection, scratch: &Scratch, cfg: &MuseGlimmerConfig, final_norm: &OpsBuffer| {
            match mode {
                ChunkMode::Advance => {}
                ChunkMode::VerifyAll => {
                    tape.rms_norm(
                        scratch.x_cur.as_buf(),
                        None,
                        Some(final_norm.as_buf()),
                        scratch.x_norm.as_buf(),
                        count,
                        h,
                        eps,
                        0.0,
                    );
                    tape.lm_head_batch(
                        lm_head,
                        scratch.x_norm.as_buf(),
                        scratch.x_h.as_buf(),
                        scratch.x_sum.as_buf(),
                        Some(scratch.win_ids.as_buf()),
                        Some(scratch.win_vals.as_buf()),
                        None,
                        scratch.logits.as_buf(),
                        count,
                        h,
                        cfg.vocab,
                        cfg.unpadded_vocab,
                        false,
                        cfg.final_logit_softcap,
                        n_tiles,
                    );
                }
                ChunkMode::EmitLast { need_logits } => {
                    let last_off = (count - 1) * h * 4;
                    tape.rms_norm(
                        scratch.x_cur.at(last_off),
                        None,
                        Some(final_norm.as_buf()),
                        scratch.x_norm.as_buf(),
                        1,
                        h,
                        eps,
                        0.0,
                    );
                    if need_logits {
                        tape.project(
                            lm_head,
                            scratch.x_norm.as_buf(),
                            scratch.x_h.as_buf(),
                            scratch.x_sum.as_buf(),
                            scratch.logits.as_buf(),
                            1,
                            false,
                        );
                        tape.logit_softcap_greedy(
                            scratch.logits.as_buf(),
                            scratch.win_ids.as_buf(),
                            scratch.win_vals.as_buf(),
                            cfg.vocab,
                            cfg.unpadded_vocab,
                            cfg.final_logit_softcap,
                        );
                    } else {
                        tape.lm_head_greedy(
                            lm_head,
                            scratch.x_norm.as_buf(),
                            scratch.win_ids.as_buf(),
                            scratch.win_vals.as_buf(),
                            scratch.logits.as_buf(),
                            cfg.vocab,
                            cfg.unpadded_vocab,
                            cfg.final_logit_softcap,
                        );
                    }
                }
            }
        };

        if mode != ChunkMode::Advance {
            if let Some(lm_head) = self.lm_head {
                encode_head(&mut self.tape, lm_head, &self.scratch, &self.cfg, &self.final_norm);
                self.tape.execute(gpu, &[])?;
                self.tape.clear();
            } else {
                if !self.tape.is_empty() {
                    self.tape.execute(gpu, &[])?;
                    self.tape.clear();
                }
                let (_transient_head, lm_head) = c.pack_transient_projection(self.cfg.head_base)?;
                encode_head(&mut self.tape, lm_head, &self.scratch, &self.cfg, &self.final_norm);
                self.tape.execute(gpu, &[])?;
                self.tape.clear();
            }
        } else if !self.tape.is_empty() {
            self.tape.execute(gpu, &[])?;
            self.tape.clear();
        }

        let mut captured = Vec::new();
        if n_taps > 0 && n_cap_rows > 0 {
            let taps_sl = self.taps.as_ref().unwrap().as_slice::<f32>(n_taps * n_cap_rows * h);
            captured.reserve(n_cap_rows);
            for row in 0..n_cap_rows {
                let mut cat = Vec::with_capacity(n_taps * h);
                for ti in 0..n_taps {
                    let off = (ti * n_cap_rows + row) * h;
                    cat.extend_from_slice(&taps_sl[off..off + h]);
                }
                captured.push(cat);
            }
        }

        if mode == ChunkMode::Advance {
            return Ok((Vec::new(), Vec::new(), captured));
        }

        let n_rows = if mode == ChunkMode::VerifyAll { count } else { 1 };
        let wids = self.scratch.win_ids.as_slice::<u32>(n_rows * n_tiles);
        let wvals = self.scratch.win_vals.as_slice::<f32>(n_rows * n_tiles);
        let mut winners = Vec::with_capacity(n_rows);
        for row in 0..n_rows {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = u32::MAX;
            let r_off = row * n_tiles;
            for (&id, &v) in wids[r_off..r_off + n_tiles]
                .iter()
                .zip(wvals[r_off..r_off + n_tiles].iter())
            {
                if v.is_nan() {
                    return Err(format!("non-finite muse_glimmer logit at row {row}"));
                }
                if v > best_v || (v == best_v && id < best_i) {
                    best_v = v;
                    best_i = id;
                }
            }
            if !best_v.is_finite() || best_i as usize >= self.cfg.unpadded_vocab {
                return Err(format!("invalid muse_glimmer greedy token at row {row}"));
            }
            winners.push(best_i);
        }

        let logits = if matches!(mode, ChunkMode::EmitLast { need_logits: true }) {
            self.scratch.logits.as_slice::<f32>(self.cfg.unpadded_vocab).to_vec()
        } else {
            Vec::new()
        };
        Ok((logits, winners, captured))
    }

    pub(crate) fn forward_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
    ) -> Result<(Vec<f32>, Option<u32>), String> {
        let (logits, tok, _) =
            self.forward_tokens_capturing(c, tokens, start_pos, need_logits, true, None)?;
        Ok((logits, tok))
    }

    pub(crate) fn advance_tokens(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
    ) -> Result<(), String> {
        let _ = self.forward_tokens_capturing(c, tokens, start_pos, false, false, None)?;
        Ok(())
    }

    pub(crate) fn forward_tokens_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        need_logits: bool,
        emit_greedy: bool,
        capture_layers: Option<&[usize]>,
    ) -> Result<(Vec<f32>, Option<u32>, Vec<Vec<f32>>), String> {
        if tokens.is_empty() {
            return Err("empty muse_glimmer token slice".into());
        }
        if start_pos + tokens.len() > self.limit {
            return Err(format!(
                "muse_glimmer context length {} exceeds limit {}",
                start_pos + tokens.len(),
                self.limit
            ));
        }
        let total = tokens.len();
        let cap_start = if capture_layers.is_some() {
            total.saturating_sub(DFLASH_CAPTURE_TAIL)
        } else {
            total
        };
        let mut all_captured = Vec::new();
        let mut offset = 0usize;
        let mut last_logits = Vec::new();
        let mut last_tok = None;

        while offset < total {
            let chunk_len = (total - offset).min(PREFILL_CHUNK);
            let is_last = offset + chunk_len == total;
            let chunk = &tokens[offset..offset + chunk_len];
            let mode = if !is_last {
                ChunkMode::Advance
            } else if need_logits {
                ChunkMode::EmitLast { need_logits: true }
            } else if emit_greedy {
                ChunkMode::EmitLast { need_logits: false }
            } else {
                ChunkMode::Advance
            };
            let (ext_taps, cap_skip) = if let Some(ext) = capture_layers {
                if offset + chunk_len <= cap_start {
                    (None, chunk_len)
                } else {
                    (Some(ext), cap_start.saturating_sub(offset))
                }
            } else {
                (None, chunk_len)
            };
            let (logits, winners, mut cap) =
                self.run_chunk_gpu(c, chunk, start_pos + offset, mode, ext_taps, cap_skip, None)?;
            if !cap.is_empty() {
                all_captured.append(&mut cap);
            }
            if is_last {
                last_logits = logits;
                last_tok = winners.first().copied();
            }
            offset += chunk_len;
        }
        Ok((last_logits, last_tok, all_captured))
    }

    /// Linear speculative verification (`1..=16` tokens) with zero rollback replay cost
    /// (sliding ring `kv_cap >= sliding_window + PREFILL_CHUNK` ensures rejected slots never
    /// collide with live entries).
    pub(crate) fn verify_greedy_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        start_pos: usize,
        capture_layers: Option<&[usize]>,
    ) -> Result<(Vec<u32>, usize, Vec<Vec<f32>>), String> {
        if tokens.is_empty() || tokens.len() > MAX_VERIFY_TOKENS {
            return Err(format!(
                "muse_glimmer verify window {} out of 1..={MAX_VERIFY_TOKENS}",
                tokens.len()
            ));
        }
        if start_pos + tokens.len() > self.limit {
            return Err(format!(
                "muse_glimmer verify length {} exceeds limit {}",
                start_pos + tokens.len(),
                self.limit
            ));
        }
        let (_, mut ids, mut captured) = self.run_chunk_gpu(
            c,
            tokens,
            start_pos,
            ChunkMode::VerifyAll,
            capture_layers,
            0,
            None,
        )?;
        let accepted = ids
            .iter()
            .zip(&tokens[1..])
            .take_while(|(a, b)| a == b)
            .count();
        let keep = accepted + 1;
        ids.truncate(keep);
        if capture_layers.is_some() {
            captured.truncate(keep);
        }
        Ok((ids, 0, captured))
    }

    /// Branching-tree speculative verification (`2..=16` nodes, `parents[0] == -1`).
    /// Compacts accepted path KV slots (`base_pos + path[j] -> base_pos + j`) cleanly
    /// via a single-dispatch batched Metal kernel across all layers.
    pub(crate) fn verify_tree_capturing(
        &mut self,
        c: &Checkpoint,
        tokens: &[u32],
        parents: &[i8],
        start_pos: usize,
        capture_layers: Option<&[usize]>,
    ) -> Result<(Vec<u32>, usize, Vec<Vec<f32>>), String> {
        if tokens.len() != parents.len() || !(2..=MAX_VERIFY_TOKENS).contains(&tokens.len()) {
            return Err("invalid muse_glimmer speculative tree window".into());
        }
        let tree = crate::linear::attention::TreeMeta::from_parents(parents)?;
        let max_depth = tree.depth[..tokens.len()].iter().copied().max().unwrap_or(0) as usize;
        if start_pos + max_depth >= self.limit {
            return Err(format!(
                "muse_glimmer tree verify pos {} exceeds limit {}",
                start_pos + max_depth,
                self.limit
            ));
        }
        let ops_tree = OpsTreeMeta {
            tree_mode: 1,
            parents: tree.parent,
            depths: tree.depth,
            anc_mask: tree.anc_mask,
        };
        let (_, target_ids, mut captured) = self.run_chunk_gpu(
            c,
            tokens,
            start_pos,
            ChunkMode::VerifyAll,
            capture_layers,
            0,
            Some(&ops_tree),
        )?;

        // Walk root (0) along target greedy predictions.
        let mut path_arr = [0u8; 16];
        let mut keep = 0usize;
        let mut emitted = Vec::with_capacity(tokens.len());
        let mut cur = 0usize;
        path_arr[keep] = 0;
        keep += 1;
        loop {
            let pred = target_ids[cur];
            emitted.push(pred);
            if let Some(child) =
                (cur + 1..tokens.len()).find(|&j| parents[j] as usize == cur && tokens[j] == pred)
            {
                path_arr[keep] = child as u8;
                keep += 1;
                cur = child;
            } else {
                break;
            }
        }

        let path_captured = if capture_layers.is_some() && captured.len() == tokens.len() {
            (0..keep)
                .map(|j| std::mem::take(&mut captured[path_arr[j] as usize]))
                .collect()
        } else {
            Vec::new()
        };

        let needs_compact = (0..keep).any(|j| path_arr[j] as usize != j);
        if needs_compact {
            self.pending_tree_accept = Some(PendingTreeAccept {
                base_pos: start_pos,
                keep,
                path: path_arr,
            });
        }
        Ok((emitted, 0, path_captured))
    }

    pub(crate) fn snapshot_prompt(&mut self, c: &Checkpoint, pos: usize) -> Option<MuseGlimmerPromptSnap> {
        let gpu = c.gpu().ok()?;
        self.flush_pending_tree_accept(gpu).ok()?;
        let mut ptrs = Vec::with_capacity(self.kv.len() * 4);
        let mut kv_caps = Vec::with_capacity(self.kv.len());
        for kv in &self.kv {
            kv_caps.push(kv.kv_cap);
            kv.raw_ptrs(&mut ptrs);
        }
        let bufs = gpu.clone_buffers(&ptrs)?;
        Some(MuseGlimmerPromptSnap { pos, kv_caps, bufs })
    }

    pub(crate) fn restore_prompt_snapshot(&mut self, c: &Checkpoint, snap: &MuseGlimmerPromptSnap) -> bool {
        let Ok(gpu) = c.gpu() else { return false };
        self.pending_tree_accept = None;
        if snap.kv_caps.len() != self.kv.len() {
            return false;
        }
        for (kv, &cap) in self.kv.iter_mut().zip(&snap.kv_caps) {
            if kv.is_sliding {
                if kv.kv_cap != cap {
                    return false;
                }
            } else if kv.kv_cap < cap {
                let old_cap = kv.kv_cap;
                if kv.ensure_cap(gpu, cap, 0).is_err() || kv.kv_cap < cap {
                    return false;
                }
                if kv.kv_cap != old_cap {
                    self.tree_kv_dirty = true;
                }
            }
        }
        let mut ptrs = Vec::with_capacity(self.kv.len() * 4);
        for kv in &self.kv {
            kv.raw_ptrs(&mut ptrs);
        }
        gpu.restore_buffers(&snap.bufs, &ptrs)
    }

    pub(crate) fn clone_live(&mut self, c: &Checkpoint, pos: usize) -> Option<Self> {
        if pos == 0 {
            return None;
        }
        let gpu = c.gpu().ok()?;
        self.flush_pending_tree_accept(gpu).ok()?;
        let mut cloned = Self::new(c).ok()?;
        cloned.set_context_limit(self.limit);
        for (dst, src) in cloned.kv.iter_mut().zip(&self.kv) {
            if dst.kv_cap < src.kv_cap {
                if dst.ensure_cap(gpu, src.kv_cap, 0).is_err() {
                    return None;
                }
                cloned.tree_kv_dirty = true;
            }
        }
        let mut src_ptrs = Vec::with_capacity(self.kv.len() * 4);
        let mut dst_ptrs = Vec::with_capacity(cloned.kv.len() * 4);
        for kv in &self.kv {
            kv.raw_ptrs(&mut src_ptrs);
        }
        for kv in &cloned.kv {
            kv.raw_ptrs(&mut dst_ptrs);
        }
        let snap = gpu.clone_buffers(&src_ptrs)?;
        if !gpu.restore_buffers(&snap, &dst_ptrs) {
            return None;
        }
        Some(cloned)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Map, json};
    use std::fs;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn make_bf16_bytes(vals: &[f32]) -> (Vec<u8>, Vec<f32>) {
        let mut raw = Vec::with_capacity(vals.len() * 2);
        let mut exact = Vec::with_capacity(vals.len());
        for &v in vals {
            let b = (v.to_bits().wrapping_add(0x7fff + ((v.to_bits() >> 16) & 1)) >> 16) as u16;
            raw.extend_from_slice(&b.to_le_bytes());
            exact.push(f32::from_bits(u32::from(b) << 16));
        }
        (raw, exact)
    }

    #[test]
    fn muse_glimmer_direct_taps_and_snapshot_clone_live_parity() {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "inferrax_mg_unit_{}_{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let (h, inter, nq, nk, hd, vocab, n_layers) = (64usize, 128usize, 2usize, 1usize, 64usize, 32usize, 4usize);
        let (q_dim, kv_dim) = (nq * hd, nk * hd);
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut next_f = |scale: f32| -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 32) as f64) / (u32::MAX as f64);
            ((u * 2.0 - 1.0) as f32) * scale
        };

        let mut header = Map::new();
        let mut data = Vec::new();
        let mut push_bf16 = |name: &str, shape: &[usize], vals: &[f32]| -> Vec<f32> {
            while !data.len().is_multiple_of(8) {
                data.push(0);
            }
            let (raw, exact) = make_bf16_bytes(vals);
            let start = data.len();
            data.extend_from_slice(&raw);
            let end = data.len();
            header.insert(
                name.to_owned(),
                json!({ "dtype": "BF16", "shape": shape, "data_offsets": [start, end] }),
            );
            exact
        };

        let emb_vals: Vec<f32> = (0..vocab * h).map(|_| next_f(0.4)).collect();
        let emb_exact = push_bf16("model.language_model.embed_tokens.weight", &[vocab, h], &emb_vals);
        for l in 0..n_layers {
            let lp = format!("model.language_model.layers.{l}");
            for n in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
            ] {
                let v: Vec<f32> = (0..h).map(|_| next_f(0.1)).collect();
                push_bf16(&format!("{lp}.{n}"), &[h], &v);
            }
            for (s, r, c) in [
                ("self_attn.q_proj", q_dim, h),
                ("self_attn.k_proj", kv_dim, h),
                ("self_attn.v_proj", kv_dim, h),
                ("self_attn.gate_proj", q_dim, h),
                ("self_attn.o_proj", h, q_dim),
                ("mlp.gate_proj", inter, h),
                ("mlp.up_proj", inter, h),
                ("mlp.down_proj", h, inter),
            ] {
                let v: Vec<f32> = (0..r * c).map(|_| next_f(0.1)).collect();
                push_bf16(&format!("{lp}.{s}.weight"), &[r, c], &v);
            }
        }
        let fn_v: Vec<f32> = (0..h).map(|_| 1.0 + next_f(0.1)).collect();
        push_bf16("model.language_model.norm.weight", &[h], &fn_v);
        let lh_v: Vec<f32> = (0..vocab * h).map(|_| next_f(0.25)).collect();
        push_bf16("lm_head.weight", &[vocab, h], &lh_v);

        let hb = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut sf = Vec::with_capacity(8 + hb.len() + data.len());
        sf.extend_from_slice(&(hb.len() as u64).to_le_bytes());
        sf.extend_from_slice(&hb);
        sf.extend_from_slice(&data);
        fs::write(dir.join("model.safetensors"), sf).unwrap();
        fs::write(
            dir.join("config.json"),
            serde_json::to_vec_pretty(&json!({
                "model_type": "muse_glimmer",
                "text_config": {
                    "model_type": "muse_glimmer_text",
                    "vocab_size": vocab,
                    "hidden_size": h,
                    "intermediate_size": inter,
                    "num_hidden_layers": n_layers,
                    "num_attention_heads": nq,
                    "num_key_value_heads": nk,
                    "head_dim": hd,
                    "max_position_embeddings": 1024,
                    "sliding_window": 8,
                    "rms_norm_eps": 1e-5,
                    "post_norm_eps": 1e-8,
                    "qk_scale_factor": 3.87,
                    "output_multiplier": 0.2,
                    "final_logit_softcapping": 20.0,
                    "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
                    "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0.0],
                    "tie_word_embeddings": false
                }
            }))
            .unwrap(),
        )
        .unwrap();

        let ckpt = unsafe { Checkpoint::open(&dir) }.unwrap();
        let mut mg = MuseGlimmer::new(&ckpt).unwrap();

        // 1) Tap ID 0 captures the exact scaleless-RMSNormed input entering layer 0 (matches SGLang/llama.cpp).
        let prompt = [3u32, 7, 11, 2];
        let (_, _, taps) = mg
            .forward_tokens_capturing(&ckpt, &prompt, 0, true, true, Some(&[0, 2]))
            .unwrap();
        assert_eq!(taps.len(), prompt.len());
        assert_eq!(taps[0].len(), 2 * h);
        for (row, &tok) in prompt.iter().enumerate() {
            let raw = &emb_exact[tok as usize * h..(tok as usize + 1) * h];
            let msq = raw.iter().map(|&v| v * v).sum::<f32>() / (h as f32);
            let inv = (msq + 1e-5f32).sqrt().recip();
            for c in 0..h {
                let expected = raw[c] * inv;
                assert!(
                    (taps[row][c] - expected).abs() < 1e-5,
                    "tap[0] row={row} col={c}: got {}, expected {expected}",
                    taps[row][c]
                );
            }
        }

        // 2) snapshot_prompt -> advance past INITIAL_GLOBAL_KV_CAP (256) -> restore_prompt_snapshot
        //    AND clone_live -> independent divergence -> bit-exact parity with fresh decoder!
        let snap = mg.snapshot_prompt(&ckpt, prompt.len()).unwrap();
        let mut cloned = mg.clone_live(&ckpt, prompt.len()).unwrap();
        assert_eq!(cloned.taps_count, 0, "clone_live must start with taps_count == 0");

        // Advance original past global KV growth (pos > 256).
        let grow_toks: Vec<u32> = (0..260).map(|i| (i % vocab) as u32).collect();
        mg.advance_tokens(&ckpt, &grow_toks, prompt.len()).unwrap();
        assert!(mg.kv[3].kv_cap >= 512, "expected global KV layer to grow past 256");

        // Restore smaller snapshot onto already-grown KV buffers!
        assert!(mg.restore_prompt_snapshot(&ckpt, &snap));
        let (lg_restored, tok_restored) = mg.forward_tokens(&ckpt, &[5, 9], prompt.len(), true).unwrap();
        let (lg_cloned, tok_cloned) = cloned.forward_tokens(&ckpt, &[5, 9], prompt.len(), true).unwrap();

        let mut fresh = MuseGlimmer::new(&ckpt).unwrap();
        let full = [3u32, 7, 11, 2, 5, 9];
        let (lg_fresh, tok_fresh) = fresh.forward_tokens(&ckpt, &full, 0, true).unwrap();
        assert_eq!(tok_restored, tok_fresh);
        assert_eq!(tok_cloned, tok_fresh);
        let d1 = lg_restored.iter().zip(&lg_fresh).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let d2 = lg_cloned.iter().zip(&lg_fresh).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d1 < 1e-4, "restore_prompt_snapshot after KV growth diverged: {d1}");
        assert!(d2 < 1e-4, "clone_live diverged: {d2}");

        let _ = fs::remove_dir_all(&dir);
    }
}
