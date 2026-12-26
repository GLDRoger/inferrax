// Part of linear.m: GPU-resident DeepSeek-V4.1 & DeepSeek-V3/V3.2/V4 single-CB Metal bridge.
// Reuses EmlxLinear's Metal 4.1 command queue / residency set, quant.inc NAX/SIMT matmul
// dispatcher, and Metal 3.2 fallback (`EMLX_METAL_VERSION=3`).

typedef struct {
    id<MTLComputePipelineState> dense_proj;
    id<MTLComputePipelineState> affine_proj;
    id<MTLComputePipelineState> hc_pre_norm;
    id<MTLComputePipelineState> hc_sinkhorn;
    id<MTLComputePipelineState> hc_post;
    id<MTLComputePipelineState> mean_hc;
    id<MTLComputePipelineState> engram_gate;
    id<MTLComputePipelineState> rms_norm;
    id<MTLComputePipelineState> rope_heads;
    id<MTLComputePipelineState> kv_norm_rope_write;
    id<MTLComputePipelineState> ring_kv_restore;
    id<MTLComputePipelineState> compressor_pool;
    id<MTLComputePipelineState> comp_restore;
    id<MTLComputePipelineState> idx_score;
    id<MTLComputePipelineState> idx_score_nax;
    id<MTLComputePipelineState> idx_cand_blocks;
    id<MTLComputePipelineState> idx_topk;
    id<MTLComputePipelineState> sparse_attn_512;
    id<MTLComputePipelineState> sparse_attn_512_nax;
    id<MTLComputePipelineState> sparse_attn_gen;
    id<MTLComputePipelineState> wo_a_bf16_r4;
    id<MTLComputePipelineState> wo_a_gen;
    id<MTLComputePipelineState> group_slice;
    id<MTLComputePipelineState> clamped_swiglu;
    id<MTLComputePipelineState> vec_add;
    id<MTLComputePipelineState> moe_select;
    id<MTLComputePipelineState> moe_group;
    id<MTLComputePipelineState> moe_w13_u3;
    id<MTLComputePipelineState> moe_w13_u3_grp;
    id<MTLComputePipelineState> moe_w2_u3;
    id<MTLComputePipelineState> moe_w2_u3_grp;
    id<MTLComputePipelineState> moe_reduce_add;
    id<MTLComputePipelineState> moe_w13_mxfp4;
    id<MTLComputePipelineState> moe_w13_gen;
    id<MTLComputePipelineState> moe_w2_gen;
    id<MTLComputePipelineState> markov_tiles;
    id<MTLComputePipelineState> markov_pick;
    id<MTLComputePipelineState> greedy_tiles;
    id<MTLComputePipelineState> greedy_pick;
    id<MTLComputePipelineState> v3_mla_kv_write;
    id<MTLComputePipelineState> v3_mla_flash;
    id<MTLComputePipelineState> v3_head_proj;
} DsPipelines;

@interface EmlxDsState : NSObject {
@public
    DsPipelines p;
    // Reusable scratch buffers (grown lazily, released cleanly on dealloc)
    id<MTLBuffer> s_streams;      // shared: [count, hc_mult, dim]
    id<MTLBuffer> s_pre_a;        // shared: [count, hc_mult] (ping-pong pre_mix)
    id<MTLBuffer> s_pre_b;        // shared: [count, hc_mult]
    id<MTLBuffer> s_post;         // private: [count, hc_mult]
    id<MTLBuffer> s_comb;         // private: [count, hc_mult * hc_mult]
    id<MTLBuffer> s_rsqrt;        // private: [count]
    id<MTLBuffer> s_mixes;        // private: [count, (2+hc_mult)*hc_mult]
    id<MTLBuffer> s_xnorm;        // private: [count, dim]
    id<MTLBuffer> s_qr;           // private: [count, max(q_lora, dim)]
    id<MTLBuffer> s_q;            // private: [count, n_heads * head_dim]
    id<MTLBuffer> s_kv;           // private: [count, max(head_dim, kv_rank + qk_rope)]
    id<MTLBuffer> s_o;            // private: [count, n_heads * head_dim]
    id<MTLBuffer> s_omid;         // private: [count, max(o_groups * o_lora, dim)]
    id<MTLBuffer> s_sub;          // private: [count, dim]
    id<MTLBuffer> s_comp_kv;      // private: [count, head_dim]
    id<MTLBuffer> s_comp_sc;      // private: [count, head_dim]
    id<MTLBuffer> s_latent;       // private: [count, head_dim]
    id<MTLBuffer> s_idx_q;        // private: [count, idx_heads * idx_dim]
    id<MTLBuffer> s_idx_k;        // private: [count, idx_dim]
    id<MTLBuffer> s_idx_w;        // private: [count, idx_heads]
    id<MTLBuffer> s_idx_sc;       // private: [count, score_stride]
    id<MTLBuffer> s_idx_blk;      // private: [count, max_blocks]
    id<MTLBuffer> s_cand_mask;    // private: [count, score_stride]
    id<MTLBuffer> s_topk_idxs;    // private: [count, idx_topk]
    id<MTLBuffer> s_eng_in;       // shared:  [count, max_engram_in]
    id<MTLBuffer> s_eng_kv;       // private: [count, (hc_mult+1)*dim]
    id<MTLBuffer> s_gate_logits;  // private: [count, max_experts]
    id<MTLBuffer> s_moe_ids;      // shared:  [n_layers * count * top_k]
    id<MTLBuffer> s_moe_wts;      // private: [count * top_k]
    id<MTLBuffer> s_moe_sel;      // private: [count * top_k * 24B]
    id<MTLBuffer> s_moe_grp;      // private: [count * top_k * 48B]
    id<MTLBuffer> s_moe_gcnt;     // private: 16 B
    id<MTLBuffer> s_moe_hid;      // private: [count * top_k * inter]
    id<MTLBuffer> s_moe_slot;     // private: [count * top_k * dim]
    id<MTLBuffer> s_sh_g;         // private: [count * max(inter, dense_inter)]
    id<MTLBuffer> s_sh_u;         // private: [count * max(inter, dense_inter)]
    id<MTLBuffer> s_sh_out;       // private: [count * dim]
    id<MTLBuffer> s_grp_in;       // private: [count * group_in]
    id<MTLBuffer> s_grp_out;      // private: [count * o_lora_rank]
    id<MTLBuffer> s_main_hid;     // shared:  [count * n_targets * dim]
    id<MTLBuffer> s_logits;       // shared:  [count * vocab]
    id<MTLBuffer> s_tiles;        // private: [count * ceil(vocab/256) * 8B]
    id<MTLBuffer> s_out_ids;      // shared:  [max(count, 16) * 4B]
    id<MTLBuffer> s_ctrl;         // shared:  status[n_layers] + stop + invalid
    id<MTLBuffer> s_async_ctrl;   // shared:  async overlap_hits stop(0) + invalid
    id<MTLBuffer> s_qwork;        // private: quant NAX scratch (16 MiB+)
    id<MTLBuffer> s_v3_qa;        // private: [count * n_heads * kv_rank]
    id<MTLBuffer> s_v3_qpe;       // private: [count * n_heads * qk_rope]
    id<MTLBuffer> s_v3_olat;      // private: [count * n_heads * kv_rank]
    id<MTLEvent> overlap_event;   // Metal 3.2 GPU-side ordering between overlap_hits and forward
    uint64_t overlap_ev_val;
    BOOL overlap_inflight;
}
@end

@implementation EmlxDsState
- (void)dealloc {
    id<MTLBuffer> bufs[] = {
        s_streams, s_pre_a, s_pre_b, s_post, s_comb, s_rsqrt, s_mixes, s_xnorm,
        s_qr, s_q, s_kv, s_o, s_omid, s_sub, s_comp_kv, s_comp_sc, s_latent,
        s_idx_q, s_idx_k, s_idx_w, s_idx_sc, s_idx_blk, s_cand_mask, s_topk_idxs,
        s_eng_in, s_eng_kv, s_gate_logits, s_moe_ids, s_moe_wts, s_moe_sel,
        s_moe_grp, s_moe_gcnt, s_moe_hid, s_moe_slot, s_sh_g, s_sh_u, s_sh_out,
        s_grp_in, s_grp_out, s_main_hid, s_logits, s_tiles, s_out_ids, s_ctrl,
        s_async_ctrl, s_qwork, s_v3_qa, s_v3_qpe, s_v3_olat
    };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(*bufs); ++i) {
        if (bufs[i]) mtl4_untrack_buffer(bufs[i]);
    }
}
@end

static inline bool ds_ensure_buf(id<MTLDevice> dev, id<MTLBuffer> __strong *slot,
                                 size_t need, bool shared) {
    size_t sz = need < 256u ? 256u : ((need + 255u) & ~(size_t)255u);
    if (*slot && (*slot).length >= sz) return true;
    if (*slot) {
        mtl4_untrack_buffer(*slot);
        *slot = nil;
    }
    MTLResourceOptions opts = (shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)
                            | MTLResourceHazardTrackingModeUntracked;
    id<MTLBuffer> b = [dev newBufferWithLength:sz options:opts];
    if (!b) return false;
    *slot = b;
    return true;
}

static EmlxDsState *ds_ensure_pipelines(EmlxLinear *linear, char *error, size_t capacity) {
    if (linear->ds) return (EmlxDsState *)linear->ds;
    id<MTLDevice> dev = linear->queue.device;
    id<MTLLibrary> lib = linear->library;
    EmlxDsState *st = [EmlxDsState new];
    if (!st || !lib) {
        report(error, capacity, @"Could not initialize DeepSeek Metal pipelines");
        return nil;
    }
    NSString *names[] = {
        @"ds_dense_proj", @"ds_affine_proj",
        @"ds_hc_pre_norm", @"ds_hc_sinkhorn", @"ds_hc_post", @"ds_mean_hc",
        @"ds_engram_gate", @"ds_rms_norm", @"ds_rope_heads",
        @"ds_kv_norm_rope_write", @"ds_ring_kv_restore",
        @"ds_compressor_pool", @"ds_comp_restore",
        @"ds_idx_score", @"ds_idx_cand_blocks", @"ds_idx_topk",
        @"ds_v41_sparse_attn", @"ds_v41_sparse_attn_gen",
        @"ds_wo_a_grouped_bf16_r4", @"ds_wo_a_grouped_gen", @"ds_group_slice",
        @"ds_clamped_swiglu", @"ds_vec_add",
        @"ds_moe_select", @"ds_moe_group",
        @"ds_moe_w13_swiglu_u3", @"ds_moe_w13_swiglu_u3_grp",
        @"ds_moe_w2_combine_u3", @"ds_moe_w2_u3_grp", @"ds_moe_reduce_add",
        @"ds_moe_w13_swiglu_mxfp4", @"ds_moe_w13_swiglu_gen", @"ds_moe_w2_combine_gen",
        @"ds_markov_step_tiles", @"ds_markov_step_pick",
        @"ds_greedy_tiles", @"ds_greedy_pick",
        @"ds_v3_mla_kv_write", @"ds_v3_mla_flash", @"ds_v3_head_proj"
    };
    id<MTLComputePipelineState> __strong *dst[] = {
        &st->p.dense_proj, &st->p.affine_proj,
        &st->p.hc_pre_norm, &st->p.hc_sinkhorn, &st->p.hc_post, &st->p.mean_hc,
        &st->p.engram_gate, &st->p.rms_norm, &st->p.rope_heads,
        &st->p.kv_norm_rope_write, &st->p.ring_kv_restore,
        &st->p.compressor_pool, &st->p.comp_restore,
        &st->p.idx_score, &st->p.idx_cand_blocks, &st->p.idx_topk,
        &st->p.sparse_attn_512, &st->p.sparse_attn_gen,
        &st->p.wo_a_bf16_r4, &st->p.wo_a_gen, &st->p.group_slice,
        &st->p.clamped_swiglu, &st->p.vec_add,
        &st->p.moe_select, &st->p.moe_group,
        &st->p.moe_w13_u3, &st->p.moe_w13_u3_grp,
        &st->p.moe_w2_u3, &st->p.moe_w2_u3_grp, &st->p.moe_reduce_add,
        &st->p.moe_w13_mxfp4, &st->p.moe_w13_gen, &st->p.moe_w2_gen,
        &st->p.markov_tiles, &st->p.markov_pick,
        &st->p.greedy_tiles, &st->p.greedy_pick,
        &st->p.v3_mla_kv_write, &st->p.v3_mla_flash, &st->p.v3_head_proj
    };
    NSError *err = nil;
    for (size_t i = 0; i < sizeof(names) / sizeof(*names); ++i) {
        id<MTLFunction> fn = [lib newFunctionWithName:names[i]];
        if (!fn) {
            report(error, capacity, [NSString stringWithFormat:@"Missing DeepSeek kernel %@", names[i]]);
            return nil;
        }
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            report(error, capacity, err.localizedDescription ?: @"DeepSeek pipeline creation failed");
            return nil;
        }
        *dst[i] = pso;
    }
    // Optional Metal 4.1 NAX acceleration pipelines (gracefully nil on Metal 3.2 fallback)
    id<MTLFunction> fn_attn_nax = [lib newFunctionWithName:@"ds_v41_sparse_attn_nax"];
    if (fn_attn_nax) {
        st->p.sparse_attn_512_nax = [dev newComputePipelineStateWithFunction:fn_attn_nax error:&err];
    }
    id<MTLFunction> fn_idx_nax = [lib newFunctionWithName:@"ds_idx_score_nax"];
    if (fn_idx_nax) {
        st->p.idx_score_nax = [dev newComputePipelineStateWithFunction:fn_idx_nax error:&err];
    }
    linear->ds = st;
    return st;
}

static inline void ds_barrier(id<MTLComputeCommandEncoder> enc) {
    if (enc.dispatchType != MTLDispatchTypeSerial) {
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
}

typedef struct { uint32_t rows, cols, count, fmt; } DsDenseShape;
typedef struct { uint32_t rows, cols, count, bits, group, fmt; uint64_t weight_stride, param_stride; } DsAffineShape;
typedef struct { uint32_t dim, hc_mult, count, sinkhorn_iters, base_off, scale_off, norm_off, pad0; float norm_eps, hc_eps; } DsHcShape;
typedef struct { uint32_t dim, hc_mult, count, dst_stride, dst_off, pad0; } DsMeanHcShape;
typedef struct { uint32_t dim, hc_mult, count, pad0; float norm_eps, clamp_val; } DsEngramShape;
typedef struct { uint32_t width, count, weight_off, pad0; float eps; } DsRmsShape;
typedef struct { uint32_t n_heads, head_dim, rope_dim, count, base_pos, pos_stride, inverse, pad0; } DsRopeShape;
typedef struct { uint32_t head_dim, rope_dim, count, base_pos, pos_stride, ring_size, kv_mode, norm_off, save_backup, write_dst_base, pad0, pad1; float eps; } DsKvWriteShape;
typedef struct { uint32_t head_dim, start_pos, keep, count, ring_size, kv_mode, pad0, pad1; } DsRingRestoreShape;
typedef struct { uint32_t head_dim, ratio, count, base_pos, norm_off, save_snap, pad0, pad1; float eps; } DsCompPoolShape;
typedef struct { uint32_t floats_per_snap, snap_idx, pad0, pad1; } DsCompRestoreShape;
typedef struct { uint32_t count, base_pos, ratio, idx_heads, idx_dim, idx_topk, score_stride, kv_mode, uses_candidates, cand_topk_blocks, cand_block_size, pad0; } DsIdxShape;
typedef struct { uint32_t n_heads, head_dim, rope_dim, count, base_pos, window_size, compress_ratio, idx_topk, use_indices, kv_mode, sink_off, dspark_mode, dspark_win_valid, pad0, pad1, pad2; float scale; } DsAttnShape;
typedef struct { uint32_t o_groups, o_lora_rank, group_in, count, fmt, pad0; } DsWoAShape;
typedef struct { uint32_t count, o_groups, width, g, to_contig, pad0; } DsGroupSliceShape;
typedef struct { uint32_t count_elems; float limit; } DsSwiGluShape;
typedef struct { uint32_t experts, top_k, hidden, inter, count, bias_off, has_bias, layer_id, score_func, norm_topk, n_group, topk_group, expert_kind, add_shared, pad0, pad1; float route_scale, swiglu_limit; } DsMoeShape;
typedef struct { uint32_t vocab, rank, step, n_tiles; } DsMarkovShape;
typedef struct { uint32_t vocab, n_tiles, count, pad0; } DsGreedyShape;
typedef struct { uint32_t n_heads, qk_nope, qk_rope, v_dim, kv_rank, count, base_pos, kv_mode, kv_norm_off, pad0; float scale, eps; } DsV3MlaShape;
typedef struct { uint32_t n_heads, in_dim, out_dim, in_stride, rope_dim, count, base_pos, mode; } DsV3HeadMatShape;

// Unified projection dispatcher for DeepSeek:
//   - QuantFormat matrices (MXFP8, MXFP4, BF16, FP16, Int8Row, NVFP4, ...) -> quant.inc Metal 4.1 NAX / SIMT!
//   - Packed dense BF16 (cols % 16 == 0) -> quant.inc QuantFmtBf16 NAX/SIMT!
//   - Packed dense F32 / F16 / arbitrary cols -> ds_dense_proj!
//   - Legacy packed affine (2/3/4/5/6/8-bit) -> ds_affine_proj!
static bool ds_encode_proj(EmlxLinear *linear, EmlxDsState *st, id<MTLComputeCommandEncoder> enc,
                           const Projection *proj, id<MTLBuffer> x_buf, size_t x_off,
                           id<MTLBuffer> y_buf, size_t y_off, uint32_t count,
                           id<MTLBuffer> stop_buf, size_t stop_off, uint64_t stop_addr) {
    if (!proj || !proj->packed || !proj->rows || !proj->layout.cols || !count) return false;
    id<MTLBuffer> w_buf = (__bridge id<MTLBuffer>)proj->packed;
    size_t w_off = proj->packed_offset;
    uint32_t rows = (uint32_t)proj->rows;
    uint32_t cols = proj->layout.cols;

    if (proj->layout.quant_fmt > 0u) {
        uint32_t qfmt = proj->layout.quant_fmt - 1u;
        if (encode_quant_matmul_ex(linear, enc, qfmt, 0u, 0u,
                                   x_buf, x_off, w_buf, w_off, y_buf, y_off,
                                   cols, rows, count, proj->layout.tensor_scale,
                                   st->s_qwork, 0, st->s_qwork ? st->s_qwork.length : 0,
                                   0u, stop_addr, 0.0f)) {
            return true;
        }
    }
    if (proj->layout.bits == 0u) {
        if ((proj->layout.format == 2u || proj->layout.format == 1u) && (cols % 16u) == 0u) {
            uint32_t qfmt = (proj->layout.format == 2u) ? QuantFmtBf16 : QuantFmtFp16;
            if (encode_quant_matmul_ex(linear, enc, qfmt, 0u, 0u,
                                       x_buf, x_off, w_buf, w_off, y_buf, y_off,
                                       cols, rows, count, 1.0f,
                                       st->s_qwork, 0, st->s_qwork ? st->s_qwork.length : 0,
                                       0u, stop_addr, 0.0f)) {
                return true;
            }
        }
        DsDenseShape ds = {rows, cols, count, proj->layout.format};
        [enc setComputePipelineState:st->p.dense_proj];
        [enc setBytes:&ds length:sizeof(ds) atIndex:0];
        [enc setBuffer:x_buf offset:x_off atIndex:1];
        [enc setBuffer:w_buf offset:w_off atIndex:2];
        [enc setBuffer:y_buf offset:y_off atIndex:3];
        [enc setBuffer:stop_buf offset:stop_off atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rows, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        return true;
    }
    DsAffineShape as = {rows, cols, count, proj->layout.bits, proj->layout.group, proj->layout.format,
                        (uint64_t)proj->layout.weight_stride, (uint64_t)proj->layout.param_stride};
    [enc setComputePipelineState:st->p.affine_proj];
    [enc setBytes:&as length:sizeof(as) atIndex:0];
    [enc setBuffer:x_buf offset:x_off atIndex:1];
    [enc setBuffer:w_buf offset:w_off atIndex:2];
    [enc setBuffer:y_buf offset:y_off atIndex:3];
    [enc setBuffer:stop_buf offset:stop_off atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(rows, count, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    return true;
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1 Layer Descriptor (passed from Rust)
// ---------------------------------------------------------------------------
typedef struct {
    uint32_t layer_id;
    uint32_t compress_ratio;
    uint32_t is_kv_source;
    uint32_t is_index_source;
    uint32_t is_candidate_source;
    uint32_t uses_candidates;
    uint32_t has_engram;
    uint32_t engram_idx;
    uint32_t capture_target_idx; // 0xffffffff = no capture; 0..n_targets-1 = capture slot
    uint32_t expert_kind;        // 0=u3, 1=mxfp4, 2=u4, 3=u8, 4=bf16
    uint32_t has_shared_expert;
    uint32_t wo_a_num_groups;    // >0 when wo_a_groups[] holds per-group QuantMatrix slices
    // Aux F32 buffer offsets
    void *aux_buf;
    uint32_t hc_attn_base_off, hc_attn_scale_off, attn_norm_off;
    uint32_t q_norm_off, kv_norm_off, attn_sink_off;
    uint32_t comp_norm_off, idx_knorm_off;
    uint32_t hc_ffn_base_off, hc_ffn_scale_off, ffn_norm_off;
    uint32_t gate_bias_off, has_gate_bias;
    // RoPE inv_freq GPU buffer (base or YaRN)
    void *inv_freq_buf;
    // Per-layer KV / Compressor / Indexer / Expert Table GPU buffers
    void *win_kv_buf, *win_scales_buf, *win_backup_buf, *win_backup_scales_buf;
    void *comp_kv_buf, *comp_scales_buf;       // active kv_source's compress_kv cache
    void *comp_state_buf, *comp_snap_buf;      // ratio > 1 compressor state & rollback snap
    void *idx_k_buf, *idx_k_scales_buf;        // active kv_source's index_k cache
    void *expert_table_buf;                    // [MAX_RESIDENT_EXPERTS] of DsExpertPlane3 (3x u64)
    // Engram weights (when has_engram != 0)
    void *engram_qk_buf;                       // [hc_mult, dim] F32
    Projection engram_wkv;
    // Projections
    Projection hc_attn_fn;
    Projection wq_a, wq_b, wkv, wo_a, wo_b;
    Projection wo_a_groups[16];
    Projection comp_wkv, comp_wgate;
    Projection idx_wq_b, idx_wk, idx_wproj;
    Projection hc_ffn_fn;
    Projection gate;
    Projection sh_w1, sh_w3, sh_w2;
} DsV41LayerDesc;

typedef struct {
    uint32_t dim, hc_mult, hc_sinkhorn_iters, n_heads;
    uint32_t head_dim, rope_dim, q_lora_rank, o_groups;
    uint32_t o_lora_rank, window_size, idx_heads, idx_dim;
    uint32_t idx_topk, cand_topk_blocks, cand_block_size, n_experts;
    uint32_t top_k, inter, vocab, score_func;
    uint32_t norm_topk, kv_mode, n_layers, n_targets;
    uint32_t engram_in_dim; // (max_ngram - 1) * engram_n_heads * engram_head_dim
    uint32_t pad0;
    float norm_eps, hc_eps, route_scale, swiglu_limit;
    void *final_norm_buf; // [dim] F32
    Projection lm_head;
} DsV41ModelDesc;

// Execute DeepSeek-V4.1 backbone layers [start_layer .. n_layers) in ONE single Metal CB!
// If `resume_moe != 0`, starts directly at `start_layer`'s MoE FFN (skipping attention & hc_ffn_mix)!
// Returns true on GPU execution success (check `out_stop_layer`: 0 = finished all layers; >0 = MoE miss at layer `stop - 1`).
bool emlx_ds_v41_drain_overlap(void *handle, char *error, size_t capacity) {
    @autoreleasepool {
        if (!handle) return true;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxDsState *st = (EmlxDsState *)linear->ds;
        if (!st || !st->overlap_inflight) return true;
        st->overlap_inflight = NO;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            if (linear->mtl4) {
                EmlxMtl4State *m4 = (EmlxMtl4State *)linear->mtl4;
                return mtl4_signal_and_wait(m4, &linear->waits, error, capacity);
            }
        }
#endif
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) return false;
        [cmd commit];
        ++linear->waits;
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted;
    }
}

// Submit an ASYNC non-blocking Metal CB that computes a miss layer's hc_ffn_fn + hc_sinkhorn +
// shared_experts (when count < 16) + ALL HIT routed experts -> s_sub WHILE CPU ExpertCache
// reads the layer's missing experts from NVMe SSD in parallel!
bool emlx_ds_v41_overlap_hits(
    void *handle,
    const DsV41ModelDesc *m,
    const DsV41LayerDesc *layers,
    uint32_t layer_idx,
    uint32_t count,
    void *const *slabs,
    size_t slab_count,
    char *error,
    size_t capacity
) {
    @autoreleasepool {
        if (!handle || !m || !layers || !count || layer_idx >= m->n_layers) {
            report(error, capacity, @"Invalid DeepSeek-V4.1 overlap_hits arguments");
            return false;
        }
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        EmlxDsState *st = ds_ensure_pipelines(linear, error, capacity);
        if (!st) return false;
        id<MTLDevice> dev = linear->queue.device;
        if (!ds_ensure_buf(dev, &st->s_async_ctrl, 256u, true)) {
            report(error, capacity, @"DeepSeek async_ctrl allocation failed");
            return false;
        }
        uint32_t *actrl = (uint32_t *)st->s_async_ctrl.contents;
        actrl[0] = 0u; // stop = 0
        actrl[1] = 0u; // invalid = 0
        const size_t a_stop_off = 0u;
        const size_t a_inv_off = 4u;

        const DsV41LayerDesc *L = &layers[layer_idx];
        id<MTLBuffer> aux = (__bridge id<MTLBuffer>)L->aux_buf;
        uint32_t dim = m->dim, hc = m->hc_mult;
        bool run_shared = (count < 16u);

        bool use_mtl4 = false;
        id<MTLCommandBuffer> cmd3 = nil;
        id<MTLComputeCommandEncoder> enc = nil;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        EmlxMtl4State *m4 = nil;
        if (@available(macOS 26.0, *)) {
            if (linear->mtl4) {
                m4 = (EmlxMtl4State *)linear->mtl4;
                m4->u_cursor = 0;
                m4->overflow = false;
                if (mtl4_begin_cb(m4, 1)) {
                    enc = (id<MTLComputeCommandEncoder>)m4->enc_adapter;
                    use_mtl4 = true;
                }
            }
        }
#endif
        if (!use_mtl4) {
            cmd3 = sync_command_buffer(linear->queue);
            if (!cmd3) { report(error, capacity, @"Could not create async overlap CB"); return false; }
            enc = [cmd3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) { report(error, capacity, @"Could not create async overlap encoder"); return false; }
        }

        [enc useResource:st->s_async_ctrl usage:MTLResourceUsageRead];
        if (slabs && slab_count > 0u) {
            for (size_t si = 0; si < slab_count; ++si) {
                if (slabs[si]) [enc useResource:(__bridge id<MTLBuffer>)slabs[si] usage:MTLResourceUsageRead];
            }
        }

        // 1. hc_ffn_fn + hc_sinkhorn + shared_experts (with stop_addr = 0 -> 100% Metal 4.1 NAX!)
        if (run_shared) {
            DsHcShape fhcs = {dim, hc, count, m->hc_sinkhorn_iters,
                              L->hc_ffn_base_off, L->hc_ffn_scale_off, L->ffn_norm_off, 0u,
                              m->norm_eps, m->hc_eps};
            if (!ds_encode_proj(linear, st, enc, &L->hc_ffn_fn,
                                st->s_streams, 0, st->s_mixes, 0, count,
                                st->s_async_ctrl, a_stop_off, 0ull)) {
                m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                report(error, capacity, @"overlap hc_ffn_fn projection failed");
                return false;
            }
            if (L->has_shared_expert) {
                if (!ds_encode_proj(linear, st, enc, &L->sh_w1, st->s_xnorm, 0, st->s_sh_g, 0, count, st->s_async_ctrl, a_stop_off, 0ull) ||
                    !ds_encode_proj(linear, st, enc, &L->sh_w3, st->s_xnorm, 0, st->s_sh_u, 0, count, st->s_async_ctrl, a_stop_off, 0ull)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                    report(error, capacity, @"overlap shared w1/w3 failed");
                    return false;
                }
            }
            ds_barrier(enc);

            [enc setComputePipelineState:st->p.hc_sinkhorn];
            [enc setBytes:&fhcs length:sizeof(fhcs) atIndex:0];
            [enc setBuffer:st->s_mixes offset:0 atIndex:1];
            [enc setBuffer:st->s_rsqrt offset:0 atIndex:2];
            [enc setBuffer:aux offset:0 atIndex:3];
            [enc setBuffer:st->s_pre_a offset:0 atIndex:4];
            [enc setBuffer:st->s_post offset:0 atIndex:5];
            [enc setBuffer:st->s_comb offset:0 atIndex:6];
            [enc setBuffer:st->s_async_ctrl offset:a_stop_off atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            if (L->has_shared_expert) {
                DsSwiGluShape sws = {count * m->inter, m->swiglu_limit};
                [enc setComputePipelineState:st->p.clamped_swiglu];
                [enc setBytes:&sws length:sizeof(sws) atIndex:0];
                [enc setBuffer:st->s_sh_g offset:0 atIndex:1];
                [enc setBuffer:st->s_sh_u offset:0 atIndex:2];
                [enc setBuffer:st->s_sh_g offset:0 atIndex:3];
                [enc setBuffer:st->s_async_ctrl offset:a_stop_off atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((count * m->inter + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);
                if (!ds_encode_proj(linear, st, enc, &L->sh_w2, st->s_sh_g, 0, st->s_sh_out, 0, count, st->s_async_ctrl, a_stop_off, 0ull)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                    report(error, capacity, @"overlap shared w2 failed");
                    return false;
                }
            }
            ds_barrier(enc);
        }

        // 2. Compute ONLY the HIT routed experts (selected[slot].w1 != nullptr) + shared_out -> s_sub!
        DsMoeShape ms = {m->n_experts, m->top_k, dim, m->inter, count, L->gate_bias_off,
                         L->has_gate_bias, layer_idx + 1u, m->score_func, m->norm_topk, 1u, 1u,
                         L->expert_kind, L->has_shared_expert, 1u /* filter_mode=1 hits-only */, 0u,
                         m->route_scale, m->swiglu_limit};
        size_t ids_off = (size_t)layer_idx * count * m->top_k * sizeof(uint32_t);
        if (L->expert_kind == 0u && count > 1u) {
            [enc setComputePipelineState:st->p.moe_group];
            [enc setBytes:&ms length:sizeof(ms) atIndex:0];
            [enc setBuffer:st->s_moe_ids offset:ids_off atIndex:1];
            [enc setBuffer:st->s_moe_sel offset:0 atIndex:2];
            [enc setBuffer:st->s_moe_grp offset:0 atIndex:3];
            [enc setBuffer:st->s_moe_gcnt offset:0 atIndex:4];
            [enc setBuffer:st->s_async_ctrl offset:a_stop_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds_barrier(enc);

            uint32_t total_slots = count * m->top_k;
            uint32_t max_g = (total_slots + 7u * m->n_experts) / 8u;
            if (max_g > total_slots) max_g = total_slots;
            [enc setComputePipelineState:st->p.moe_w13_u3_grp];
            [enc setBytes:&ms length:sizeof(ms) atIndex:0];
            [enc setBuffer:st->s_moe_grp offset:0 atIndex:1];
            [enc setBuffer:st->s_moe_gcnt offset:0 atIndex:2];
            [enc setBuffer:st->s_xnorm offset:0 atIndex:3];
            [enc setBuffer:st->s_moe_hid offset:0 atIndex:4];
            [enc setBuffer:st->s_async_ctrl offset:a_stop_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((m->inter + 1u) / 2u, max_g, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds_barrier(enc);

            [enc setComputePipelineState:st->p.moe_w2_u3_grp];
            [enc setBytes:&ms length:sizeof(ms) atIndex:0];
            [enc setBuffer:st->s_moe_grp offset:0 atIndex:1];
            [enc setBuffer:st->s_moe_gcnt offset:0 atIndex:2];
            [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
            [enc setBuffer:st->s_moe_slot offset:0 atIndex:4];
            [enc setBuffer:st->s_async_ctrl offset:a_stop_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((dim + 3u) / 4u, max_g, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds_barrier(enc);

            [enc setComputePipelineState:st->p.moe_reduce_add];
            [enc setBytes:&ms length:sizeof(ms) atIndex:0];
            [enc setBuffer:st->s_moe_slot offset:0 atIndex:1];
            [enc setBuffer:st->s_moe_wts offset:0 atIndex:2];
            [enc setBuffer:st->s_sh_out offset:0 atIndex:3];
            [enc setBuffer:st->s_sub offset:0 atIndex:4];
            [enc setBuffer:st->s_async_ctrl offset:a_inv_off atIndex:5];
            [enc setBuffer:st->s_async_ctrl offset:a_stop_off atIndex:6];
            [enc setBuffer:st->s_moe_sel offset:0 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else if (L->expert_kind == 0u) {
            [enc setComputePipelineState:st->p.moe_w13_u3];
            [enc setBytes:&ms length:sizeof(ms) atIndex:0];
            [enc setBuffer:st->s_moe_sel offset:0 atIndex:1];
            [enc setBuffer:st->s_xnorm offset:0 atIndex:2];
            [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
            [enc setBuffer:st->s_async_ctrl offset:a_stop_off atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((m->inter + 1u) / 2u, count * m->top_k, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds_barrier(enc);

            [enc setComputePipelineState:st->p.moe_w2_u3];
            [enc setBytes:&ms length:sizeof(ms) atIndex:0];
            [enc setBuffer:st->s_moe_sel offset:0 atIndex:1];
            [enc setBuffer:st->s_moe_wts offset:0 atIndex:2];
            [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
            [enc setBuffer:st->s_sh_out offset:0 atIndex:4];
            [enc setBuffer:st->s_sub offset:0 atIndex:5];
            [enc setBuffer:st->s_async_ctrl offset:a_inv_off atIndex:6];
            [enc setBuffer:st->s_async_ctrl offset:a_stop_off atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((dim + 3u) / 4u, count, 1)
                    threadsPerThreadgroup:MTLSizeMake(m->top_k * 32u, 1, 1)];
        } else {
            [enc setComputePipelineState:(L->expert_kind == 1u ? st->p.moe_w13_mxfp4 : st->p.moe_w13_gen)];
            [enc setBytes:&ms length:sizeof(ms) atIndex:0];
            [enc setBuffer:st->s_moe_sel offset:0 atIndex:1];
            [enc setBuffer:st->s_xnorm offset:0 atIndex:2];
            [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
            [enc setBuffer:st->s_async_ctrl offset:a_stop_off atIndex:4];
            uint32_t g_rows = (L->expert_kind == 1u) ? ((m->inter + 1u) / 2u) : m->inter;
            [enc dispatchThreadgroups:MTLSizeMake(g_rows, count * m->top_k, 1)
                    threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds_barrier(enc);

            [enc setComputePipelineState:st->p.moe_w2_gen];
            [enc setBytes:&ms length:sizeof(ms) atIndex:0];
            [enc setBuffer:st->s_moe_sel offset:0 atIndex:1];
            [enc setBuffer:st->s_moe_wts offset:0 atIndex:2];
            [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
            [enc setBuffer:st->s_sh_out offset:0 atIndex:4];
            [enc setBuffer:st->s_sub offset:0 atIndex:5];
            [enc setBuffer:st->s_async_ctrl offset:a_inv_off atIndex:6];
            [enc setBuffer:st->s_async_ctrl offset:a_stop_off atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(dim, count, 1)
                    threadsPerThreadgroup:MTLSizeMake(m->top_k * 32u, 1, 1)];
        }

        // Submit ASYNC — return immediately so CPU SSD I/O runs concurrently with GPU!
        if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (@available(macOS 26.0, *)) {
                EmlxMtl4State *m4 = (EmlxMtl4State *)linear->mtl4;
                if (m4->overflow) {
                    m5_mtl4_abort_cb(m4);
                    report(error, capacity, @"Metal 4 uniform overflow in overlap_hits");
                    return false;
                }
                mtl4_commit_cb(m4, 1, nil);
            }
#endif
        } else {
            [enc endEncoding];
            if (!st->overlap_event) st->overlap_event = [dev newEvent];
            [cmd3 encodeSignalEvent:st->overlap_event value:++st->overlap_ev_val];
            [cmd3 commit];
        }
        st->overlap_inflight = YES;
        return true;
    }
}

bool emlx_ds_v41_forward(
    void *handle,
    const DsV41ModelDesc *m,
    const DsV41LayerDesc *layers,
    uint32_t start_layer,
    uint32_t end_layer,
    uint32_t resume_mode,         // 0=fresh, 1=full resume after miss, 2=miss-only resume after overlap_hits
    bool save_verify_backup,
    bool all_experts_resident,
    uint32_t base_pos,
    uint32_t count,
    const float *streams_in,      // [count, hc_mult, dim] (only copied if start_layer == 0 && !resume_moe)
    const float *engram_inputs[], // [n_engram] pointers to [count, engram_in_dim] F32 (NULL if none)
    uint32_t n_engram,
    void *const *slabs,
    size_t slab_count,
    bool run_head,
    bool emit_greedy,
    bool capture_main_hidden,
    uint32_t *out_stop_layer,
    uint32_t *out_status,         // [n_layers]
    uint32_t *out_moe_ids,        // [n_layers * count * top_k]
    float *out_logits,            // [count * vocab] if run_head && !emit_greedy (or NULL)
    uint32_t *out_greedy_ids,     // [count] if run_head && emit_greedy (or NULL)
    float *out_main_hidden,       // [count * n_targets * dim] if capture_main_hidden (or NULL)
    char *error,
    size_t capacity
) {
    @autoreleasepool {
        if (!handle || !m || !layers || !count || start_layer > end_layer || end_layer > m->n_layers) {
            report(error, capacity, @"Invalid DeepSeek-V4.1 forward arguments");
            return false;
        }
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        linear_drain_mtl4_repair(linear);
        EmlxDsState *st = ds_ensure_pipelines(linear, error, capacity);
        if (!st) return false;
        id<MTLDevice> dev = linear->queue.device;

        uint32_t dim = m->dim, hc = m->hc_mult, nh = m->n_heads, hd = m->head_dim;
        uint32_t q_dim = nh * hd;
        uint32_t omid_dim = m->o_groups * m->o_lora_rank;
        uint32_t group_in = (nh / m->o_groups) * hd;
        uint32_t min_idx_ratio = 0u;
        for (uint32_t li = 0u; li < m->n_layers; ++li) {
            if (layers[li].is_index_source && layers[li].compress_ratio > 0u) {
                if (min_idx_ratio == 0u || layers[li].compress_ratio < min_idx_ratio) {
                    min_idx_ratio = layers[li].compress_ratio;
                }
            }
        }
        uint32_t max_clen = (min_idx_ratio > 0u) ? ((base_pos + count) / min_idx_ratio) : 64u;
        uint32_t score_stride = max_clen < 64u ? 64u : max_clen;
        uint32_t max_blocks = (m->cand_block_size > 0u) ? ((score_stride + m->cand_block_size - 1u) / m->cand_block_size) : 1u;
        uint32_t n_greedy_tiles = (m->vocab + 511u) / 512u;
        uint32_t total_slots = count * m->top_k;
        uint32_t max_g_alloc = (total_slots + 7u * m->n_experts) / 8u;
        if (max_g_alloc > total_slots) max_g_alloc = total_slots;
        if (max_g_alloc == 0u) max_g_alloc = 1u;
        size_t max_qcols = (size_t)hc * dim;
        if (group_in > max_qcols) max_qcols = group_in;
        if (omid_dim > max_qcols) max_qcols = omid_dim;
        if (m->inter > max_qcols) max_qcols = m->inter;
        if (m->q_lora_rank > max_qcols) max_qcols = m->q_lora_rank;
        size_t qwork_need = (size_t)count * max_qcols * 2u + (16u << 20);
        size_t ctrl_bytes = ((size_t)m->n_layers + 4u) * sizeof(uint32_t);

        bool ok = true;
        ok &= ds_ensure_buf(dev, &st->s_streams, (size_t)count * hc * dim * 4u, true);
        ok &= ds_ensure_buf(dev, &st->s_pre_a,   (size_t)count * hc * 4u, true);
        ok &= ds_ensure_buf(dev, &st->s_pre_b,   (size_t)count * hc * 4u, true);
        ok &= ds_ensure_buf(dev, &st->s_post,    (size_t)count * hc * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_comb,    (size_t)count * hc * hc * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_rsqrt,   (size_t)count * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_mixes,   (size_t)count * (2u + hc) * hc * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_xnorm,   (size_t)count * dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_qr,      (size_t)count * (m->q_lora_rank > dim ? m->q_lora_rank : dim) * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_q,       (size_t)count * q_dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_kv,      (size_t)count * hd * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_o,       (size_t)count * q_dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_omid,    (size_t)count * (omid_dim > dim ? omid_dim : dim) * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_sub,     (size_t)count * dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_comp_kv, (size_t)count * hd * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_comp_sc, (size_t)count * hd * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_latent,  (size_t)count * hd * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_idx_q,   (size_t)count * (m->idx_heads ? m->idx_heads * m->idx_dim : 64u) * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_idx_k,   (size_t)count * (m->idx_dim ? m->idx_dim : 64u) * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_idx_w,   (size_t)count * (m->idx_heads ? m->idx_heads : 8u) * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_idx_sc,  (size_t)count * score_stride * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_idx_blk, (size_t)count * max_blocks * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_cand_mask, (size_t)count * score_stride, false);
        ok &= ds_ensure_buf(dev, &st->s_topk_idxs, (size_t)count * (m->idx_topk ? m->idx_topk : 16u) * 4u, false);
        if (n_engram > 0u && m->engram_in_dim > 0u) {
            ok &= ds_ensure_buf(dev, &st->s_eng_in, (size_t)n_engram * count * m->engram_in_dim * 4u, true);
            ok &= ds_ensure_buf(dev, &st->s_eng_kv, (size_t)count * (hc + 1u) * dim * 4u, false);
        }
        ok &= ds_ensure_buf(dev, &st->s_gate_logits, (size_t)count * m->n_experts * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_moe_ids,     (size_t)m->n_layers * count * m->top_k * 4u, true);
        ok &= ds_ensure_buf(dev, &st->s_moe_wts,     (size_t)count * m->top_k * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_moe_sel,     (size_t)count * m->top_k * 24u, false);
        ok &= ds_ensure_buf(dev, &st->s_moe_grp,     (size_t)max_g_alloc * 64u, false);
        ok &= ds_ensure_buf(dev, &st->s_moe_gcnt,    256u, false);
        ok &= ds_ensure_buf(dev, &st->s_moe_hid,     (size_t)count * m->top_k * m->inter * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_moe_slot,    (size_t)count * m->top_k * dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_sh_g,        (size_t)count * m->inter * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_sh_u,        (size_t)count * m->inter * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_sh_out,      (size_t)count * dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_grp_in,      (size_t)count * group_in * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_grp_out,     (size_t)count * m->o_lora_rank * 4u, false);
        if (capture_main_hidden && m->n_targets > 0u) {
            ok &= ds_ensure_buf(dev, &st->s_main_hid, (size_t)count * m->n_targets * dim * 4u, true);
        }
        if (run_head) {
            uint32_t head_rows = emit_greedy ? count : 1u;
            ok &= ds_ensure_buf(dev, &st->s_logits,  (size_t)head_rows * m->vocab * 4u, true);
            ok &= ds_ensure_buf(dev, &st->s_tiles,   (size_t)head_rows * n_greedy_tiles * 8u, false);
            ok &= ds_ensure_buf(dev, &st->s_out_ids, (size_t)(count < 16u ? 16u : count) * 4u, true);
        }
        ok &= ds_ensure_buf(dev, &st->s_ctrl, ctrl_bytes, true);
        ok &= ds_ensure_buf(dev, &st->s_qwork, qwork_need, false);
        if (!ok) {
            report(error, capacity, @"DeepSeek-V4.1 Metal scratch allocation failed");
            return false;
        }

        // Initialize streams & one-hot pre_mix on fresh step (start_layer == 0 && resume_mode == 0)
        if (start_layer == 0u && resume_mode == 0u) {
            if (!streams_in) {
                report(error, capacity, @"Missing streams_in for start_layer == 0");
                return false;
            }
            memcpy(st->s_streams.contents, streams_in, (size_t)count * hc * dim * sizeof(float));
            float *pre_ptr = (float *)st->s_pre_a.contents;
            memset(pre_ptr, 0, (size_t)count * hc * sizeof(float));
            for (uint32_t t = 0u; t < count; ++t) pre_ptr[(size_t)t * hc] = 1.0f;
        }
        if (n_engram > 0u && engram_inputs && m->engram_in_dim > 0u) {
            size_t plane_f = (size_t)count * m->engram_in_dim;
            float *edst = (float *)st->s_eng_in.contents;
            for (uint32_t e = 0u; e < n_engram; ++e) {
                if (engram_inputs[e]) {
                    memcpy(edst + e * plane_f, engram_inputs[e], plane_f * sizeof(float));
                }
            }
        }

        // Reset control flags: status[0..n_layers], stop (at n_layers), invalid (at n_layers + 1)
        uint32_t *ctrl = (uint32_t *)st->s_ctrl.contents;
        memset(ctrl, 0, ctrl_bytes);
        size_t stop_off = (size_t)m->n_layers * sizeof(uint32_t);
        size_t inv_off  = ((size_t)m->n_layers + 1u) * sizeof(uint32_t);
        uint64_t stop_gpu = (count == 1u || !all_experts_resident)
            ? (st->s_ctrl.gpuAddress + stop_off) : 0ull;

        bool had_overlap = st->overlap_inflight;
        bool use_mtl4 = false;
        id<MTLCommandBuffer> cmd3 = nil;
        id<MTLComputeCommandEncoder> enc = nil;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        EmlxMtl4State *m4 = nil;
        if (@available(macOS 26.0, *)) {
            if (linear->mtl4) {
                m4 = (EmlxMtl4State *)linear->mtl4;
                if (!had_overlap) {
                    m4->u_cursor = 0;
                    m4->overflow = false;
                }
                if (mtl4_begin_cb(m4, 0)) {
                    enc = (id<MTLComputeCommandEncoder>)m4->enc_adapter;
                    use_mtl4 = true;
                }
            }
        }
#endif
        if (!use_mtl4) {
            cmd3 = sync_command_buffer(linear->queue);
            if (!cmd3) { report(error, capacity, @"Could not create Metal command buffer"); return false; }
            if (had_overlap && st->overlap_event) {
                [cmd3 encodeWaitForEvent:st->overlap_event value:st->overlap_ev_val];
            }
            enc = [cmd3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) { report(error, capacity, @"Could not create Metal compute encoder"); return false; }
        }

        // Make s_ctrl and all expert cache slabs resident for indirect GPU addresses!
        [enc useResource:st->s_ctrl usage:MTLResourceUsageRead];
        if (slabs && slab_count > 0u) {
            for (size_t si = 0; si < slab_count; ++si) {
                if (slabs[si]) [enc useResource:(__bridge id<MTLBuffer>)slabs[si] usage:MTLResourceUsageRead];
            }
        }

        // Track ping-pong pre_mix buffer: layer entry reads `pre_cur` (after even # of swaps, always s_pre_a!).
        // Attention writes `attn_pre` into `s_pre_b`, FFN reads `s_pre_b` and writes `ffn_pre` into `s_pre_a`!
        id<MTLBuffer> pre_cur = st->s_pre_a;
        id<MTLBuffer> pre_alt = st->s_pre_b;

        for (uint32_t li = start_layer; li < end_layer; ++li) {
            const DsV41LayerDesc *L = &layers[li];
            id<MTLBuffer> aux = (__bridge id<MTLBuffer>)L->aux_buf;
            id<MTLBuffer> inv_f = (__bridge id<MTLBuffer>)L->inv_freq_buf;
            bool is_resumed = (li == start_layer && resume_mode != 0u);
            bool miss_only = (li == start_layer && resume_mode == 2u);
            bool defer_shared = (count < 16u);
            uint64_t lstop = (li == start_layer || (resume_mode == 2u && li == start_layer + 1u) || all_experts_resident)
                ? 0ull : stop_gpu;

            if (!is_resumed) {
                // 1. Optional Engram module (BEFORE target capture & attention!)
                if (L->has_engram && L->engram_idx < n_engram && m->engram_in_dim > 0u) {
                    size_t ein_off = (size_t)L->engram_idx * count * m->engram_in_dim * sizeof(float);
                    if (!ds_encode_proj(linear, st, enc, &L->engram_wkv,
                                        st->s_eng_in, ein_off, st->s_eng_kv, 0, count,
                                        st->s_ctrl, stop_off, lstop)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                        report(error, capacity, @"Engram wkv projection failed");
                        return false;
                    }
                    ds_barrier(enc);
                    DsEngramShape es = {dim, hc, count, 0u, m->norm_eps, 1e-6f};
                    [enc setComputePipelineState:st->p.engram_gate];
                    [enc setBytes:&es length:sizeof(es) atIndex:0];
                    [enc setBuffer:st->s_streams offset:0 atIndex:1];
                    [enc setBuffer:st->s_eng_kv offset:0 atIndex:2];
                    [enc setBuffer:(__bridge id<MTLBuffer>)L->engram_qk_buf offset:0 atIndex:3];
                    [enc setBuffer:st->s_ctrl offset:inv_off atIndex:4];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(hc, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ds_barrier(enc);
                }

                // 2. Optional DSpark target layer capture: h.mean(dim=hc_mult) BEFORE attention!
                if (capture_main_hidden && L->capture_target_idx != 0xffffffffu && m->n_targets > 0u) {
                    DsMeanHcShape ms = {dim, hc, count, m->n_targets * dim, L->capture_target_idx * dim, 0u};
                    [enc setComputePipelineState:st->p.mean_hc];
                    [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                    [enc setBuffer:st->s_streams offset:0 atIndex:1];
                    [enc setBuffer:st->s_main_hid offset:0 atIndex:2];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, count, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 3. Attention Hyper-Connection mixes + Pre-collapse + Attn RMSNorm
                DsHcShape hcs = {dim, hc, count, m->hc_sinkhorn_iters,
                                 L->hc_attn_base_off, L->hc_attn_scale_off, L->attn_norm_off, 0u,
                                 m->norm_eps, m->hc_eps};
                [enc setComputePipelineState:st->p.hc_pre_norm];
                [enc setBytes:&hcs length:sizeof(hcs) atIndex:0];
                [enc setBuffer:st->s_streams offset:0 atIndex:1];
                [enc setBuffer:pre_cur offset:0 atIndex:2];
                [enc setBuffer:aux offset:0 atIndex:3];
                [enc setBuffer:st->s_rsqrt offset:0 atIndex:4];
                [enc setBuffer:st->s_xnorm offset:0 atIndex:5];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Project mixes = x_flat @ hc_attn_fn^T (can run concurrently with hc_pre_norm!)
                if (!ds_encode_proj(linear, st, enc, &L->hc_attn_fn,
                                    st->s_streams, 0, st->s_mixes, 0, count,
                                    st->s_ctrl, stop_off, lstop)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                    report(error, capacity, @"hc_attn_fn projection failed");
                    return false;
                }
                ds_barrier(enc);

                // Sinkhorn-Knopp -> writes attn_pre into pre_alt, attn_post into s_post, attn_comb into s_comb
                [enc setComputePipelineState:st->p.hc_sinkhorn];
                [enc setBytes:&hcs length:sizeof(hcs) atIndex:0];
                [enc setBuffer:st->s_mixes offset:0 atIndex:1];
                [enc setBuffer:st->s_rsqrt offset:0 atIndex:2];
                [enc setBuffer:aux offset:0 atIndex:3];
                [enc setBuffer:pre_alt offset:0 atIndex:4];
                [enc setBuffer:st->s_post offset:0 atIndex:5];
                [enc setBuffer:st->s_comb offset:0 atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                // 4. Attention Q & Window KV projections (concurrent with Sinkhorn!)
                if (!ds_encode_proj(linear, st, enc, &L->wq_a, st->s_xnorm, 0, st->s_qr, 0, count, st->s_ctrl, stop_off, lstop) ||
                    !ds_encode_proj(linear, st, enc, &L->wkv,  st->s_xnorm, 0, st->s_kv, 0, count, st->s_ctrl, stop_off, lstop)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                    report(error, capacity, @"Attention wq_a/wkv projection failed");
                    return false;
                }
                // Optional Compressor projections (concurrent!)
                if (L->is_kv_source) {
                    if (!ds_encode_proj(linear, st, enc, &L->comp_wkv, st->s_xnorm, 0, st->s_comp_kv, 0, count, st->s_ctrl, stop_off, lstop)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                        report(error, capacity, @"Compressor wkv projection failed");
                        return false;
                    }
                    if (L->compress_ratio > 1u) {
                        if (!ds_encode_proj(linear, st, enc, &L->comp_wgate, st->s_xnorm, 0, st->s_comp_sc, 0, count, st->s_ctrl, stop_off, lstop)) {
                            m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                            report(error, capacity, @"Compressor wgate projection failed");
                            return false;
                        }
                    }
                }
                ds_barrier(enc);

                // q_norm(qr) in-place + window kv_norm/RoPE/write!
                DsRmsShape qns = {m->q_lora_rank, count, L->q_norm_off, 0u, m->norm_eps};
                [enc setComputePipelineState:st->p.rms_norm];
                [enc setBytes:&qns length:sizeof(qns) atIndex:0];
                [enc setBuffer:st->s_qr offset:0 atIndex:1];
                [enc setBuffer:aux offset:0 atIndex:2];
                [enc setBuffer:st->s_qr offset:0 atIndex:3];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:4];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (count == 1u) {
                    DsKvWriteShape kws = {hd, m->rope_dim, 1u, base_pos, 1u, m->window_size, m->kv_mode, L->kv_norm_off,
                                          save_verify_backup ? 1u : 0u, base_pos, 0u, 0u, m->norm_eps};
                    [enc setComputePipelineState:st->p.kv_norm_rope_write];
                    [enc setBytes:&kws length:sizeof(kws) atIndex:0];
                    [enc setBuffer:st->s_kv offset:0 atIndex:1];
                    [enc setBuffer:aux offset:0 atIndex:2];
                    [enc setBuffer:inv_f offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)L->win_kv_buf offset:0 atIndex:4];
                    [enc setBuffer:L->win_scales_buf ? (__bridge id<MTLBuffer>)L->win_scales_buf : st->s_rsqrt offset:0 atIndex:5];
                    [enc setBuffer:L->win_backup_buf ? (__bridge id<MTLBuffer>)L->win_backup_buf : st->s_rsqrt offset:0 atIndex:6];
                    [enc setBuffer:L->win_backup_scales_buf ? (__bridge id<MTLBuffer>)L->win_backup_scales_buf : st->s_rsqrt offset:0 atIndex:7];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                } else {
                    // Stage post-norm + post-RoPE KV in-place in s_kv (FP32, with FP16 round-trip
                    // when kv_mode == 1 so verify/prefill match sequential FP16 step bit-for-bit!)
                    DsKvWriteShape kws = {hd, m->rope_dim, count, base_pos, 1u, 0u, 0u, L->kv_norm_off,
                                          0u, 0u, (m->kv_mode == 1u ? 1u : 0u), 0u, m->norm_eps};
                    [enc setComputePipelineState:st->p.kv_norm_rope_write];
                    [enc setBytes:&kws length:sizeof(kws) atIndex:0];
                    [enc setBuffer:st->s_kv offset:0 atIndex:1];
                    [enc setBuffer:aux offset:0 atIndex:2];
                    [enc setBuffer:inv_f offset:0 atIndex:3];
                    [enc setBuffer:st->s_kv offset:0 atIndex:4];
                    [enc setBuffer:st->s_rsqrt offset:0 atIndex:5];
                    [enc setBuffer:st->s_rsqrt offset:0 atIndex:6];
                    [enc setBuffer:st->s_rsqrt offset:0 atIndex:7];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // Compressor pooling / norm -> pre-RoPE latent_out!
                uint32_t g_start = 0u, n_new_groups = 0u;
                if (L->is_kv_source && L->compress_ratio > 0u) {
                    uint32_t r = L->compress_ratio;
                    g_start = base_pos / r;
                    uint32_t g_end = (base_pos + count) / r;
                    n_new_groups = (g_end > g_start) ? (g_end - g_start) : 0u;
                    if (r == 1u) {
                        DsRmsShape cns = {hd, count, L->comp_norm_off, 0u, m->norm_eps};
                        [enc setComputePipelineState:st->p.rms_norm];
                        [enc setBytes:&cns length:sizeof(cns) atIndex:0];
                        [enc setBuffer:st->s_comp_kv offset:0 atIndex:1];
                        [enc setBuffer:aux offset:0 atIndex:2];
                        [enc setBuffer:st->s_latent offset:0 atIndex:3];
                        [enc setBuffer:st->s_ctrl offset:inv_off atIndex:4];
                        [enc setBuffer:st->s_ctrl offset:stop_off atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        DsCompPoolShape cps = {hd, r, count, base_pos, L->comp_norm_off,
                                               save_verify_backup ? 1u : 0u, 0u, 0u, m->norm_eps};
                        [enc setComputePipelineState:st->p.compressor_pool];
                        [enc setBytes:&cps length:sizeof(cps) atIndex:0];
                        [enc setBuffer:st->s_comp_kv offset:0 atIndex:1];
                        [enc setBuffer:st->s_comp_sc offset:0 atIndex:2];
                        [enc setBuffer:aux offset:0 atIndex:3];
                        [enc setBuffer:(__bridge id<MTLBuffer>)L->comp_state_buf offset:0 atIndex:4];
                        [enc setBuffer:L->comp_snap_buf ? (__bridge id<MTLBuffer>)L->comp_snap_buf : st->s_rsqrt offset:0 atIndex:5];
                        [enc setBuffer:st->s_latent offset:0 atIndex:6];
                        [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                ds_barrier(enc);

                // wq_b(qr) -> s_q
                if (!ds_encode_proj(linear, st, enc, &L->wq_b, st->s_qr, 0, st->s_q, 0, count, st->s_ctrl, stop_off, lstop)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                    report(error, capacity, @"Attention wq_b projection failed");
                    return false;
                }

                // Indexer K update (ALWAYS when is_kv_source && n_new_groups > 0 so future tokens have K!)
                // AND Compressed KV RoPE + cache write!
                if (L->is_kv_source && n_new_groups > 0u) {
                    if (L->is_index_source) {
                        if (!ds_encode_proj(linear, st, enc, &L->idx_wk, st->s_latent, 0, st->s_idx_k, 0, n_new_groups, st->s_ctrl, stop_off, lstop)) {
                            m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                            report(error, capacity, @"Indexer wk projection failed");
                            return false;
                        }
                    }
                    // Write compressed KV (RoPE at group position g * ratio, no extra norm since already normed!)
                    DsKvWriteShape ckws = {hd, m->rope_dim, n_new_groups, g_start * L->compress_ratio,
                                           L->compress_ratio, 0u, m->kv_mode, 0xffffffffu,
                                           0u, g_start, 0u, 0u, m->norm_eps};
                    [enc setComputePipelineState:st->p.kv_norm_rope_write];
                    [enc setBytes:&ckws length:sizeof(ckws) atIndex:0];
                    [enc setBuffer:st->s_latent offset:0 atIndex:1];
                    [enc setBuffer:aux offset:0 atIndex:2];
                    [enc setBuffer:inv_f offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)L->comp_kv_buf offset:0 atIndex:4];
                    [enc setBuffer:L->comp_scales_buf ? (__bridge id<MTLBuffer>)L->comp_scales_buf : st->s_rsqrt offset:0 atIndex:5];
                    [enc setBuffer:st->s_rsqrt offset:0 atIndex:6];
                    [enc setBuffer:st->s_rsqrt offset:0 atIndex:7];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(n_new_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                ds_barrier(enc);

                // Forward RoPE on Q
                uint32_t rope_tg = ((m->rope_dim >> 1) + 31u) & ~31u;
                DsRopeShape qrs = {nh, hd, m->rope_dim, count, base_pos, 1u, 0u, 0u};
                [enc setComputePipelineState:st->p.rope_heads];
                [enc setBytes:&qrs length:sizeof(qrs) atIndex:0];
                [enc setBuffer:st->s_q offset:0 atIndex:1];
                [enc setBuffer:inv_f offset:0 atIndex:2];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(nh, count, 1) threadsPerThreadgroup:MTLSizeMake(rope_tg, 1, 1)];

                // Indexer K norm + RoPE + write (when is_kv_source && is_index_source && n_new_groups > 0)
                if (L->is_kv_source && L->is_index_source && n_new_groups > 0u) {
                    DsKvWriteShape ikws = {m->idx_dim, m->rope_dim, n_new_groups, g_start * L->compress_ratio,
                                           L->compress_ratio, 0u, (m->kv_mode == 0u ? 0u : 1u), L->idx_knorm_off,
                                           0u, g_start, 0u, 0u, m->norm_eps};
                    [enc setComputePipelineState:st->p.kv_norm_rope_write];
                    [enc setBytes:&ikws length:sizeof(ikws) atIndex:0];
                    [enc setBuffer:st->s_idx_k offset:0 atIndex:1];
                    [enc setBuffer:aux offset:0 atIndex:2];
                    [enc setBuffer:inv_f offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)L->idx_k_buf offset:0 atIndex:4];
                    [enc setBuffer:L->idx_k_scales_buf ? (__bridge id<MTLBuffer>)L->idx_k_scales_buf : st->s_rsqrt offset:0 atIndex:5];
                    [enc setBuffer:st->s_rsqrt offset:0 atIndex:6];
                    [enc setBuffer:st->s_rsqrt offset:0 atIndex:7];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(n_new_groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // Indexer Q/weights/scoring/candidate-blocks/top-k ONLY when compress_len > idx_topk
                // (or when is_candidate_source && compress_len > cand_topk_blocks * cand_block_size)!
                uint32_t end_clen = (L->compress_ratio > 0u) ? ((base_pos + count) / L->compress_ratio) : 0u;
                bool need_indexer = L->is_index_source && L->compress_ratio > 0u &&
                    (end_clen > m->idx_topk ||
                     (L->is_candidate_source && m->cand_topk_blocks > 0u && m->cand_block_size > 0u &&
                      end_clen > m->cand_topk_blocks * m->cand_block_size));
                if (need_indexer) {
                    if (!ds_encode_proj(linear, st, enc, &L->idx_wq_b,  st->s_qr,    0, st->s_idx_q, 0, count, st->s_ctrl, stop_off, lstop) ||
                        !ds_encode_proj(linear, st, enc, &L->idx_wproj, st->s_xnorm, 0, st->s_idx_w, 0, count, st->s_ctrl, stop_off, lstop)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                        report(error, capacity, @"Indexer wq_b/weights_proj failed");
                        return false;
                    }
                    ds_barrier(enc);
                    DsRopeShape iqrs = {m->idx_heads, m->idx_dim, m->rope_dim, count, base_pos, 1u, 0u, 0u};
                    [enc setComputePipelineState:st->p.rope_heads];
                    [enc setBytes:&iqrs length:sizeof(iqrs) atIndex:0];
                    [enc setBuffer:st->s_idx_q offset:0 atIndex:1];
                    [enc setBuffer:inv_f offset:0 atIndex:2];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(m->idx_heads, count, 1) threadsPerThreadgroup:MTLSizeMake(rope_tg, 1, 1)];
                    ds_barrier(enc);

                    uint32_t eff_cand = (L->uses_candidates && m->cand_topk_blocks > 0u && m->cand_block_size > 0u &&
                                         end_clen > m->cand_topk_blocks * m->cand_block_size) ? 1u : 0u;
                    DsIdxShape is = {count, base_pos, L->compress_ratio, m->idx_heads,
                                     m->idx_dim, m->idx_topk, end_clen, (m->kv_mode == 0u ? 0u : 1u),
                                     eff_cand, m->cand_topk_blocks, m->cand_block_size, 0u};
                    if (st->p.idx_score_nax && m->idx_dim == 128u && m->kv_mode != 0u && count >= 16u) {
                        [enc setComputePipelineState:st->p.idx_score_nax];
                        [enc setBytes:&is length:sizeof(is) atIndex:0];
                        [enc setBuffer:st->s_idx_q offset:0 atIndex:1];
                        [enc setBuffer:st->s_idx_w offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)L->idx_k_buf offset:0 atIndex:3];
                        [enc setBuffer:L->idx_k_scales_buf ? (__bridge id<MTLBuffer>)L->idx_k_scales_buf : st->s_rsqrt offset:0 atIndex:4];
                        [enc setBuffer:st->s_cand_mask offset:0 atIndex:5];
                        [enc setBuffer:st->s_idx_sc offset:0 atIndex:6];
                        [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((end_clen + 63u) / 64u, (count + 63u) / 64u, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:st->p.idx_score];
                        [enc setBytes:&is length:sizeof(is) atIndex:0];
                        [enc setBuffer:st->s_idx_q offset:0 atIndex:1];
                        [enc setBuffer:st->s_idx_w offset:0 atIndex:2];
                        [enc setBuffer:(__bridge id<MTLBuffer>)L->idx_k_buf offset:0 atIndex:3];
                        [enc setBuffer:L->idx_k_scales_buf ? (__bridge id<MTLBuffer>)L->idx_k_scales_buf : st->s_rsqrt offset:0 atIndex:4];
                        [enc setBuffer:st->s_cand_mask offset:0 atIndex:5];
                        [enc setBuffer:st->s_idx_sc offset:0 atIndex:6];
                        [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                        [enc dispatchThreadgroups:MTLSizeMake((end_clen + 3u) / 4u, count, 1)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                    ds_barrier(enc);

                    if (L->is_candidate_source && m->cand_topk_blocks > 0u && m->cand_block_size > 0u &&
                        end_clen > m->cand_topk_blocks * m->cand_block_size) {
                        [enc setComputePipelineState:st->p.idx_cand_blocks];
                        [enc setBytes:&is length:sizeof(is) atIndex:0];
                        [enc setBuffer:st->s_idx_sc offset:0 atIndex:1];
                        [enc setBuffer:st->s_idx_blk offset:0 atIndex:2];
                        [enc setBuffer:st->s_cand_mask offset:0 atIndex:3];
                        [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                    [enc setComputePipelineState:st->p.idx_topk];
                    [enc setBytes:&is length:sizeof(is) atIndex:0];
                    [enc setBuffer:st->s_idx_sc offset:0 atIndex:1];
                    [enc setBuffer:st->s_topk_idxs offset:0 atIndex:2];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                ds_barrier(enc);

                // 5. Unified Sparse Attention + FUSED Inverse RoPE Epilogue!
                DsAttnShape as = {nh, hd, m->rope_dim, count, base_pos, m->window_size, L->compress_ratio,
                                  m->idx_topk, (L->compress_ratio > 0u && end_clen > m->idx_topk) ? 1u : 0u,
                                  m->kv_mode, L->attn_sink_off, 0u, 0u, (count > 1u ? 1u : 0u), 0u, 0u, 1.0f / sqrtf((float)hd)};
                bool use_attn_nax = (st->p.sparse_attn_512_nax != nil && hd == 512u &&
                                     (nh % 16u) == 0u && m->rope_dim <= 64u && count >= 4u);
                [enc setComputePipelineState:(use_attn_nax ? st->p.sparse_attn_512_nax :
                                              (hd == 512u ? st->p.sparse_attn_512 : st->p.sparse_attn_gen))];
                [enc setBytes:&as length:sizeof(as) atIndex:0];
                [enc setBuffer:st->s_q offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->win_kv_buf offset:0 atIndex:2];
                [enc setBuffer:L->win_scales_buf ? (__bridge id<MTLBuffer>)L->win_scales_buf : st->s_rsqrt offset:0 atIndex:3];
                [enc setBuffer:L->comp_kv_buf ? (__bridge id<MTLBuffer>)L->comp_kv_buf : (__bridge id<MTLBuffer>)L->win_kv_buf offset:0 atIndex:4];
                [enc setBuffer:L->comp_scales_buf ? (__bridge id<MTLBuffer>)L->comp_scales_buf : st->s_rsqrt offset:0 atIndex:5];
                [enc setBuffer:st->s_topk_idxs offset:0 atIndex:6];
                [enc setBuffer:aux offset:0 atIndex:7];
                [enc setBuffer:inv_f offset:0 atIndex:8];
                [enc setBuffer:st->s_o offset:0 atIndex:9];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:10];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:11];
                [enc setBuffer:st->s_kv offset:0 atIndex:12];
                [enc dispatchThreadgroups:(use_attn_nax ? MTLSizeMake(nh / 16u, count, 1) : MTLSizeMake(nh, count, 1))
                        threadsPerThreadgroup:MTLSizeMake(use_attn_nax ? 128 : 256, 1, 1)];
                ds_barrier(enc);

                // Commit tail min(count, window_size) entries of s_kv into win_kv_buf (with verify backup!)
                if (count > 1u) {
                    uint32_t n_commit = count < m->window_size ? count : m->window_size;
                    uint32_t t0 = count - n_commit;
                    DsKvWriteShape cws = {hd, 0u, n_commit, 0u, 1u, m->window_size, m->kv_mode, 0xffffffffu,
                                          save_verify_backup ? 1u : 0u, base_pos + t0, 0u, 0u, m->norm_eps};
                    [enc setComputePipelineState:st->p.kv_norm_rope_write];
                    [enc setBytes:&cws length:sizeof(cws) atIndex:0];
                    [enc setBuffer:st->s_kv offset:(size_t)t0 * hd * sizeof(float) atIndex:1];
                    [enc setBuffer:aux offset:0 atIndex:2];
                    [enc setBuffer:inv_f offset:0 atIndex:3];
                    [enc setBuffer:(__bridge id<MTLBuffer>)L->win_kv_buf offset:0 atIndex:4];
                    [enc setBuffer:L->win_scales_buf ? (__bridge id<MTLBuffer>)L->win_scales_buf : st->s_rsqrt offset:0 atIndex:5];
                    [enc setBuffer:L->win_backup_buf ? (__bridge id<MTLBuffer>)L->win_backup_buf : st->s_rsqrt offset:0 atIndex:6];
                    [enc setBuffer:L->win_backup_scales_buf ? (__bridge id<MTLBuffer>)L->win_backup_scales_buf : st->s_rsqrt offset:0 atIndex:7];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(n_commit, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 6. Grouped Low-Rank Output Projection wo_a -> wo_b
                if (L->wo_a_num_groups == m->o_groups && (count >= 4u || L->wo_a_groups[0].layout.quant_fmt > 0u)) {
                    // Use Metal 4.1 NAX / QuantMatrix per group!
                    for (uint32_t g = 0u; g < m->o_groups; ++g) {
                        id<MTLBuffer> x_src = st->s_o;
                        size_t x_src_off = (size_t)g * group_in * sizeof(float);
                        id<MTLBuffer> y_dst = st->s_omid;
                        size_t y_dst_off = (size_t)g * m->o_lora_rank * sizeof(float);
                        if (count > 1u) {
                            DsGroupSliceShape gs = {count, m->o_groups, group_in, g, 1u, 0u};
                            [enc setComputePipelineState:st->p.group_slice];
                            [enc setBytes:&gs length:sizeof(gs) atIndex:0];
                            [enc setBuffer:st->s_o offset:0 atIndex:1];
                            [enc setBuffer:st->s_grp_in offset:0 atIndex:2];
                            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((group_in + 255u) / 256u, count, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            ds_barrier(enc);
                            x_src = st->s_grp_in; x_src_off = 0;
                            y_dst = st->s_grp_out; y_dst_off = 0;
                        }
                        if (!ds_encode_proj(linear, st, enc, &L->wo_a_groups[g],
                                            x_src, x_src_off, y_dst, y_dst_off, count,
                                            st->s_ctrl, stop_off, lstop)) {
                            m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                            report(error, capacity, @"wo_a group projection failed");
                            return false;
                        }
                        if (count > 1u) {
                            ds_barrier(enc);
                            DsGroupSliceShape us = {count, m->o_groups, m->o_lora_rank, g, 0u, 0u};
                            [enc setComputePipelineState:st->p.group_slice];
                            [enc setBytes:&us length:sizeof(us) atIndex:0];
                            [enc setBuffer:st->s_omid offset:0 atIndex:1];
                            [enc setBuffer:st->s_grp_out offset:0 atIndex:2];
                            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((m->o_lora_rank + 255u) / 256u, count, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            ds_barrier(enc);
                        }
                    }
                    if (count == 1u) ds_barrier(enc);
                } else {
                    uint32_t wfmt = (L->wo_a.layout.quant_fmt == 2u) ? 2u
                                  : (L->wo_a.layout.quant_fmt == 1u) ? 1u : L->wo_a.layout.format;
                    DsWoAShape ws = {m->o_groups, m->o_lora_rank, group_in, count, wfmt, 0u};
                    if (wfmt == 2u && (m->o_lora_rank % 4u) == 0u && (group_in % 128u) == 0u) {
                        [enc setComputePipelineState:st->p.wo_a_bf16_r4];
                        [enc setBytes:&ws length:sizeof(ws) atIndex:0];
                        [enc setBuffer:st->s_o offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)L->wo_a.packed offset:L->wo_a.packed_offset atIndex:2];
                        [enc setBuffer:st->s_omid offset:0 atIndex:3];
                        [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((omid_dim + 15u) / 16u, count, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:st->p.wo_a_gen];
                        [enc setBytes:&ws length:sizeof(ws) atIndex:0];
                        [enc setBuffer:st->s_o offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)L->wo_a.packed offset:L->wo_a.packed_offset atIndex:2];
                        [enc setBuffer:st->s_omid offset:0 atIndex:3];
                        [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(omid_dim, count, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    ds_barrier(enc);
                }

                if (!ds_encode_proj(linear, st, enc, &L->wo_b, st->s_omid, 0, st->s_sub, 0, count, st->s_ctrl, stop_off, lstop)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                    report(error, capacity, @"Attention wo_b projection failed");
                    return false;
                }
                ds_barrier(enc);

                // 7. Attention Hyper-Connection Post-Mix into streams!
                [enc setComputePipelineState:st->p.hc_post];
                [enc setBytes:&hcs length:sizeof(hcs) atIndex:0];
                [enc setBuffer:st->s_sub offset:0 atIndex:1];
                [enc setBuffer:st->s_streams offset:0 atIndex:2];
                [enc setBuffer:st->s_post offset:0 atIndex:3];
                [enc setBuffer:st->s_comb offset:0 atIndex:4];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:5];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);

                // 8. FFN Pre-collapse (using attn_pre in pre_alt!) + FFN RMSNorm + Router Gate!
                DsHcShape fhcs = {dim, hc, count, m->hc_sinkhorn_iters,
                                  L->hc_ffn_base_off, L->hc_ffn_scale_off, L->ffn_norm_off, 0u,
                                  m->norm_eps, m->hc_eps};
                [enc setComputePipelineState:st->p.hc_pre_norm];
                [enc setBytes:&fhcs length:sizeof(fhcs) atIndex:0];
                [enc setBuffer:st->s_streams offset:0 atIndex:1];
                [enc setBuffer:pre_alt offset:0 atIndex:2];
                [enc setBuffer:aux offset:0 atIndex:3];
                [enc setBuffer:st->s_rsqrt offset:0 atIndex:4];
                [enc setBuffer:st->s_xnorm offset:0 atIndex:5];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (!defer_shared) {
                    // Prefill (count >= 16): run hc_ffn_fn + shared_experts BEFORE moe_select with lstop=0 -> 100% NAX!
                    if (!ds_encode_proj(linear, st, enc, &L->hc_ffn_fn,
                                        st->s_streams, 0, st->s_mixes, 0, count,
                                        st->s_ctrl, stop_off, lstop)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                        report(error, capacity, @"hc_ffn_fn projection failed");
                        return false;
                    }
                    ds_barrier(enc);

                    [enc setComputePipelineState:st->p.hc_sinkhorn];
                    [enc setBytes:&fhcs length:sizeof(fhcs) atIndex:0];
                    [enc setBuffer:st->s_mixes offset:0 atIndex:1];
                    [enc setBuffer:st->s_rsqrt offset:0 atIndex:2];
                    [enc setBuffer:aux offset:0 atIndex:3];
                    [enc setBuffer:pre_cur offset:0 atIndex:4];
                    [enc setBuffer:st->s_post offset:0 atIndex:5];
                    [enc setBuffer:st->s_comb offset:0 atIndex:6];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                    [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    if (!ds_encode_proj(linear, st, enc, &L->gate, st->s_xnorm, 0, st->s_gate_logits, 0, count, st->s_ctrl, stop_off, lstop)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                        report(error, capacity, @"MoE router gate projection failed");
                        return false;
                    }
                    if (L->has_shared_expert) {
                        if (!ds_encode_proj(linear, st, enc, &L->sh_w1, st->s_xnorm, 0, st->s_sh_g, 0, count, st->s_ctrl, stop_off, lstop) ||
                            !ds_encode_proj(linear, st, enc, &L->sh_w3, st->s_xnorm, 0, st->s_sh_u, 0, count, st->s_ctrl, stop_off, lstop)) {
                            m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                            report(error, capacity, @"Shared expert w1/w3 projection failed");
                            return false;
                        }
                    }
                    ds_barrier(enc);

                    if (L->has_shared_expert) {
                        DsSwiGluShape sws = {count * m->inter, m->swiglu_limit};
                        [enc setComputePipelineState:st->p.clamped_swiglu];
                        [enc setBytes:&sws length:sizeof(sws) atIndex:0];
                        [enc setBuffer:st->s_sh_g offset:0 atIndex:1];
                        [enc setBuffer:st->s_sh_u offset:0 atIndex:2];
                        [enc setBuffer:st->s_sh_g offset:0 atIndex:3];
                        [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((count * m->inter + 255u) / 256u, 1, 1)
                                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        ds_barrier(enc);
                        if (!ds_encode_proj(linear, st, enc, &L->sh_w2, st->s_sh_g, 0, st->s_sh_out, 0, count, st->s_ctrl, stop_off, lstop)) {
                            m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                            report(error, capacity, @"Shared expert w2 projection failed");
                            return false;
                        }
                    }
                } else {
                    // Decode / Verify (count < 16): run router gate immediately so moe_select
                    // can bail BEFORE hc_ffn_fn & shared_experts, letting overlap_hits run them
                    // concurrently with SSD expert I/O!
                    ds_barrier(enc);
                    if (!ds_encode_proj(linear, st, enc, &L->gate, st->s_xnorm, 0, st->s_gate_logits, 0, count, st->s_ctrl, stop_off, lstop)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                        report(error, capacity, @"MoE router gate projection failed");
                        return false;
                    }
                    ds_barrier(enc);
                }
            } // end !is_resumed

            // 9. MoE Select (checks expert_table_buf; sets stop = li + 1 on miss!
            // When miss_only (resume_mode == 2), swaps hit slots -> nullptr & resolves misses!)
            uint32_t fmode = miss_only ? 2u : 0u;
            DsMoeShape ms = {m->n_experts, m->top_k, dim, m->inter, count, L->gate_bias_off,
                             L->has_gate_bias, li + 1u, m->score_func, m->norm_topk, 1u, 1u,
                             L->expert_kind, L->has_shared_expert, fmode, 0u, m->route_scale, m->swiglu_limit};
            size_t ids_off = (size_t)li * count * m->top_k * sizeof(uint32_t);
            size_t stat_off = (size_t)li * sizeof(uint32_t);
            [enc setComputePipelineState:st->p.moe_select];
            [enc setBytes:&ms length:sizeof(ms) atIndex:0];
            [enc setBuffer:st->s_gate_logits offset:0 atIndex:1];
            [enc setBuffer:aux offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->expert_table_buf offset:0 atIndex:3];
            [enc setBuffer:st->s_moe_ids offset:ids_off atIndex:4];
            [enc setBuffer:st->s_moe_wts offset:0 atIndex:5];
            [enc setBuffer:st->s_moe_sel offset:0 atIndex:6];
            [enc setBuffer:st->s_ctrl offset:stat_off atIndex:7];
            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds_barrier(enc);

            // Deferred hc_ffn_fn + shared_experts for decode/verify when NOT already computed by overlap_hits!
            if (defer_shared && !miss_only) {
                uint64_t post_sel_stop = all_experts_resident ? 0ull : stop_gpu;
                DsHcShape fhcs_d = {dim, hc, count, m->hc_sinkhorn_iters,
                                    L->hc_ffn_base_off, L->hc_ffn_scale_off, L->ffn_norm_off, 0u,
                                    m->norm_eps, m->hc_eps};
                if (!ds_encode_proj(linear, st, enc, &L->hc_ffn_fn,
                                    st->s_streams, 0, st->s_mixes, 0, count,
                                    st->s_ctrl, stop_off, post_sel_stop)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                    report(error, capacity, @"hc_ffn_fn projection failed");
                    return false;
                }
                if (L->has_shared_expert) {
                    if (!ds_encode_proj(linear, st, enc, &L->sh_w1, st->s_xnorm, 0, st->s_sh_g, 0, count, st->s_ctrl, stop_off, post_sel_stop) ||
                        !ds_encode_proj(linear, st, enc, &L->sh_w3, st->s_xnorm, 0, st->s_sh_u, 0, count, st->s_ctrl, stop_off, post_sel_stop)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                        report(error, capacity, @"Shared expert w1/w3 projection failed");
                        return false;
                    }
                }
                ds_barrier(enc);

                [enc setComputePipelineState:st->p.hc_sinkhorn];
                [enc setBytes:&fhcs_d length:sizeof(fhcs_d) atIndex:0];
                [enc setBuffer:st->s_mixes offset:0 atIndex:1];
                [enc setBuffer:st->s_rsqrt offset:0 atIndex:2];
                [enc setBuffer:aux offset:0 atIndex:3];
                [enc setBuffer:pre_cur offset:0 atIndex:4];
                [enc setBuffer:st->s_post offset:0 atIndex:5];
                [enc setBuffer:st->s_comb offset:0 atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (L->has_shared_expert) {
                    DsSwiGluShape sws = {count * m->inter, m->swiglu_limit};
                    [enc setComputePipelineState:st->p.clamped_swiglu];
                    [enc setBytes:&sws length:sizeof(sws) atIndex:0];
                    [enc setBuffer:st->s_sh_g offset:0 atIndex:1];
                    [enc setBuffer:st->s_sh_u offset:0 atIndex:2];
                    [enc setBuffer:st->s_sh_g offset:0 atIndex:3];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((count * m->inter + 255u) / 256u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ds_barrier(enc);
                    if (!ds_encode_proj(linear, st, enc, &L->sh_w2, st->s_sh_g, 0, st->s_sh_out, 0, count, st->s_ctrl, stop_off, post_sel_stop)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                        report(error, capacity, @"Shared expert w2 projection failed");
                        return false;
                    }
                }
                ds_barrier(enc);
            }

            // 10. Indirect Routed Experts (3-bit affine fast path + grouped path + MXFP4 + general!)
            if (L->expert_kind == 0u && count > 1u) {
                [enc setComputePipelineState:st->p.moe_group];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_moe_ids offset:ids_off atIndex:1];
                [enc setBuffer:st->s_moe_sel offset:0 atIndex:2];
                [enc setBuffer:st->s_moe_grp offset:0 atIndex:3];
                [enc setBuffer:st->s_moe_gcnt offset:0 atIndex:4];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                ds_barrier(enc);

                uint32_t max_g = max_g_alloc;
                [enc setComputePipelineState:st->p.moe_w13_u3_grp];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_moe_grp offset:0 atIndex:1];
                [enc setBuffer:st->s_moe_gcnt offset:0 atIndex:2];
                [enc setBuffer:st->s_xnorm offset:0 atIndex:3];
                [enc setBuffer:st->s_moe_hid offset:0 atIndex:4];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((m->inter + 1u) / 2u, max_g, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                ds_barrier(enc);

                [enc setComputePipelineState:st->p.moe_w2_u3_grp];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_moe_grp offset:0 atIndex:1];
                [enc setBuffer:st->s_moe_gcnt offset:0 atIndex:2];
                [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
                [enc setBuffer:st->s_moe_slot offset:0 atIndex:4];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake((dim + 3u) / 4u, max_g, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                ds_barrier(enc);

                [enc setComputePipelineState:st->p.moe_reduce_add];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_moe_slot offset:0 atIndex:1];
                [enc setBuffer:st->s_moe_wts offset:0 atIndex:2];
                [enc setBuffer:st->s_sh_out offset:0 atIndex:3];
                [enc setBuffer:st->s_sub offset:0 atIndex:4];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:5];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:6];
                [enc setBuffer:st->s_moe_sel offset:0 atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            } else if (L->expert_kind == 0u) {
                // Single-token decode fused 3-bit affine w1+w3+SwiGLU & 4-row w2+combine+shared_add!
                [enc setComputePipelineState:st->p.moe_w13_u3];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_moe_sel offset:0 atIndex:1];
                [enc setBuffer:st->s_xnorm offset:0 atIndex:2];
                [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((m->inter + 1u) / 2u, count * m->top_k, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                ds_barrier(enc);

                [enc setComputePipelineState:st->p.moe_w2_u3];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_moe_sel offset:0 atIndex:1];
                [enc setBuffer:st->s_moe_wts offset:0 atIndex:2];
                [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
                [enc setBuffer:st->s_sh_out offset:0 atIndex:4];
                [enc setBuffer:st->s_sub offset:0 atIndex:5];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake((dim + 3u) / 4u, count, 1)
                        threadsPerThreadgroup:MTLSizeMake(m->top_k * 32u, 1, 1)];
            } else {
                // MXFP4 / 4-bit / 8-bit / BF16 experts!
                [enc setComputePipelineState:(L->expert_kind == 1u ? st->p.moe_w13_mxfp4 : st->p.moe_w13_gen)];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_moe_sel offset:0 atIndex:1];
                [enc setBuffer:st->s_xnorm offset:0 atIndex:2];
                [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                uint32_t g_rows = (L->expert_kind == 1u) ? ((m->inter + 1u) / 2u) : m->inter;
                [enc dispatchThreadgroups:MTLSizeMake(g_rows, count * m->top_k, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                ds_barrier(enc);

                [enc setComputePipelineState:st->p.moe_w2_gen];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_moe_sel offset:0 atIndex:1];
                [enc setBuffer:st->s_moe_wts offset:0 atIndex:2];
                [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
                [enc setBuffer:st->s_sh_out offset:0 atIndex:4];
                [enc setBuffer:st->s_sub offset:0 atIndex:5];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(dim, count, 1)
                        threadsPerThreadgroup:MTLSizeMake(m->top_k * 32u, 1, 1)];
            }
            ds_barrier(enc);

            // 11. FFN Hyper-Connection Post-Mix into streams!
            DsHcShape fhcs2 = {dim, hc, count, m->hc_sinkhorn_iters, 0u, 0u, 0u, 0u, m->norm_eps, m->hc_eps};
            [enc setComputePipelineState:st->p.hc_post];
            [enc setBytes:&fhcs2 length:sizeof(fhcs2) atIndex:0];
            [enc setBuffer:st->s_sub offset:0 atIndex:1];
            [enc setBuffer:st->s_streams offset:0 atIndex:2];
            [enc setBuffer:st->s_post offset:0 atIndex:3];
            [enc setBuffer:st->s_comb offset:0 atIndex:4];
            [enc setBuffer:st->s_ctrl offset:inv_off atIndex:5];
            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds_barrier(enc);
        }

        // 12. Final hc_pre collapse + final RMSNorm + LM Head + optional Greedy Argmax!
        if (run_head && end_layer == m->n_layers) {
            DsHcShape fin = {dim, hc, count, 0u, 0u, 0u, 0u, 0u, m->norm_eps, m->hc_eps};
            [enc setComputePipelineState:st->p.hc_pre_norm];
            [enc setBytes:&fin length:sizeof(fin) atIndex:0];
            [enc setBuffer:st->s_streams offset:0 atIndex:1];
            [enc setBuffer:pre_cur offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)m->final_norm_buf offset:0 atIndex:3];
            [enc setBuffer:st->s_rsqrt offset:0 atIndex:4];
            [enc setBuffer:st->s_xnorm offset:0 atIndex:5];
            [enc setBuffer:st->s_ctrl offset:inv_off atIndex:6];
            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds_barrier(enc);

            // For single-logit prefill (emit_greedy == false && count > 1), only project last token if requested!
            // Here we project all `count` tokens when verify/emit_greedy, or last token when !emit_greedy && out_logits expects 1 row?
            // Caller passes count == 1 for single decode or count = verify_len for verify; for prefill we project only the last row!
            uint32_t head_rows = emit_greedy ? count : 1u;
            size_t head_x_off = emit_greedy ? 0u : ((size_t)(count - 1u) * dim * sizeof(float));
            if (!ds_encode_proj(linear, st, enc, &m->lm_head,
                                st->s_xnorm, head_x_off, st->s_logits, 0, head_rows,
                                st->s_ctrl, stop_off, stop_gpu)) {
                m5_abort_encoder(enc, use_mtl4, linear->mtl4);
                report(error, capacity, @"DeepSeek LM head projection failed");
                return false;
            }
            if (emit_greedy) {
                ds_barrier(enc);
                DsGreedyShape gs = {m->vocab, n_greedy_tiles, count, 0u};
                [enc setComputePipelineState:st->p.greedy_tiles];
                [enc setBytes:&gs length:sizeof(gs) atIndex:0];
                [enc setBuffer:st->s_logits offset:0 atIndex:1];
                [enc setBuffer:st->s_tiles offset:0 atIndex:2];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_greedy_tiles, count, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                ds_barrier(enc);

                [enc setComputePipelineState:st->p.greedy_pick];
                [enc setBytes:&gs length:sizeof(gs) atIndex:0];
                [enc setBuffer:st->s_tiles offset:0 atIndex:1];
                [enc setBuffer:st->s_out_ids offset:0 atIndex:2];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:3];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // Submit & Wait!
        if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (@available(macOS 26.0, *)) {
                EmlxMtl4State *m4 = (EmlxMtl4State *)linear->mtl4;
                if (m4->overflow) {
                    m5_mtl4_abort_cb(m4);
                    report(error, capacity, @"Metal 4 uniform buffer overflow in DeepSeek forward");
                    return false;
                }
                mtl4_commit_cb(m4, 0, nil);
                if (!mtl4_signal_and_wait(m4, &linear->waits, error, capacity)) return false;
            }
#endif
        } else {
            [enc endEncoding];
            [cmd3 commit];
            ++linear->waits;
            [cmd3 waitUntilCompleted];
            if (cmd3.status != MTLCommandBufferStatusCompleted) {
                report(error, capacity, cmd3.error.localizedDescription ?: @"Metal command buffer failed");
                return false;
            }
        }
        st->overlap_inflight = NO;

        uint32_t stop_val = ctrl[m->n_layers];
        uint32_t inv_val  = ctrl[m->n_layers + 1u];
        if (had_overlap && st->s_async_ctrl) {
            inv_val |= ((const uint32_t *)st->s_async_ctrl.contents)[1];
        }
        if (out_stop_layer) *out_stop_layer = stop_val;
        if (out_status) memcpy(out_status, ctrl, (size_t)m->n_layers * sizeof(uint32_t));
        if (out_moe_ids) {
            memcpy(out_moe_ids, st->s_moe_ids.contents, (size_t)m->n_layers * count * m->top_k * sizeof(uint32_t));
        }
        if (stop_val == 0u) {
            if (inv_val != 0u) {
                report(error, capacity, @"Non-finite value detected in DeepSeek-V4.1 GPU forward");
                return false;
            }
            if (capture_main_hidden && out_main_hidden && m->n_targets > 0u) {
                memcpy(out_main_hidden, st->s_main_hid.contents, (size_t)count * m->n_targets * dim * sizeof(float));
            }
            if (run_head && end_layer == m->n_layers) {
                if (emit_greedy && out_greedy_ids) {
                    memcpy(out_greedy_ids, st->s_out_ids.contents, (size_t)count * sizeof(uint32_t));
                } else if (!emit_greedy && out_logits) {
                    memcpy(out_logits, st->s_logits.contents, (size_t)m->vocab * sizeof(float));
                }
            }
        }
        return true;
    }
}

// Instant O(1) rollback of overwritten sliding-window KV slots and compressor states after verify!
bool emlx_ds_v41_rollback(
    void *handle,
    const DsV41ModelDesc *m,
    const DsV41LayerDesc *layers,
    uint32_t start_pos,
    uint32_t keep,
    uint32_t count,
    char *error,
    size_t capacity
) {
    @autoreleasepool {
        if (!handle || !m || !layers || keep == 0u || keep >= count) return true;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        linear_drain_mtl4_repair(linear);
        EmlxDsState *st = ds_ensure_pipelines(linear, error, capacity);
        if (!st) return false;
        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) { report(error, capacity, @"Could not create rollback CB"); return false; }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        if (!enc) { report(error, capacity, @"Could not create rollback encoder"); return false; }

        uint32_t n_restore = count - keep;
        for (uint32_t li = 0u; li < m->n_layers; ++li) {
            const DsV41LayerDesc *L = &layers[li];
            if (L->win_kv_buf && L->win_backup_buf) {
                DsRingRestoreShape rs = {m->head_dim, start_pos, keep, count, m->window_size, m->kv_mode, 0u, 0u};
                [enc setComputePipelineState:st->p.ring_kv_restore];
                [enc setBytes:&rs length:sizeof(rs) atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->win_kv_buf offset:0 atIndex:1];
                [enc setBuffer:L->win_scales_buf ? (__bridge id<MTLBuffer>)L->win_scales_buf : (__bridge id<MTLBuffer>)L->win_kv_buf offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->win_backup_buf offset:0 atIndex:3];
                [enc setBuffer:L->win_backup_scales_buf ? (__bridge id<MTLBuffer>)L->win_backup_scales_buf : (__bridge id<MTLBuffer>)L->win_backup_buf offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((m->head_dim + 255u) / 256u, n_restore, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            if (L->is_kv_source && L->compress_ratio > 1u && L->comp_state_buf && L->comp_snap_buf) {
                uint32_t n_floats = 2u * L->compress_ratio * m->head_dim;
                DsCompRestoreShape cs = {n_floats, keep - 1u, 0u, 0u};
                [enc setComputePipelineState:st->p.comp_restore];
                [enc setBytes:&cs length:sizeof(cs) atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->comp_state_buf offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->comp_snap_buf offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake((n_floats + 255u) / 256u, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }
        [enc endEncoding];
        [cmd commit];
        ++linear->waits;
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted;
    }
}

// ---------------------------------------------------------------------------
// DeepSeek-V4.1 Native DSpark / MTP Speculative Drafter (3 Layers + Markov Head)
// ---------------------------------------------------------------------------
typedef struct {
    uint32_t dim, hc_mult, hc_sinkhorn_iters, n_heads;
    uint32_t head_dim, rope_dim, q_lora_rank, o_groups;
    uint32_t o_lora_rank, window_size, n_experts, top_k;
    uint32_t inter, vocab, score_func, norm_topk;
    uint32_t kv_mode, n_mtp_layers, block_size, markov_rank;
    uint32_t n_targets, pad0;
    float norm_eps, hc_eps, route_scale, swiglu_limit;
    void *main_norm_buf;   // [dim] F32
    void *out_norm_buf;    // [dim] F32
    void *markov_embed_buf; // BF16 [vocab, markov_rank]
    void *markov_head_buf;  // BF16 [vocab, markov_rank]
    Projection main_proj;
    Projection lm_head;
} DsV41MtpDesc;

// Seed the 3 MTP layers' 128-slot window_kv_cache from committed backbone main_hidden!
bool emlx_ds_v41_mtp_seed(
    void *handle,
    const DsV41MtpDesc *m,
    const DsV41LayerDesc *layers,
    uint32_t base_pos,
    uint32_t count,
    const float *main_hidden_in, // [count, n_targets * dim]
    char *error,
    size_t capacity
) {
    @autoreleasepool {
        if (!handle || !m || !layers || !count || !main_hidden_in) return false;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        linear_drain_mtl4_repair(linear);
        EmlxDsState *st = ds_ensure_pipelines(linear, error, capacity);
        if (!st) return false;
        id<MTLDevice> dev = linear->queue.device;

        // Only the tail `min(count, window_size)` tokens can remain in the ring buffer!
        uint32_t skip = (count > m->window_size) ? (count - m->window_size) : 0u;
        uint32_t eff_count = count - skip;
        uint32_t eff_base = base_pos + skip;
        size_t in_stride = (size_t)m->n_targets * m->dim;

        bool ok = true;
        ok &= ds_ensure_buf(dev, &st->s_main_hid, (size_t)eff_count * in_stride * 4u, true);
        ok &= ds_ensure_buf(dev, &st->s_xnorm,    (size_t)eff_count * m->dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_kv,       (size_t)eff_count * m->head_dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_ctrl,     256u, true);
        ok &= ds_ensure_buf(dev, &st->s_qwork,    16u << 20, false);
        if (!ok) { report(error, capacity, @"MTP seed scratch allocation failed"); return false; }

        memcpy(st->s_main_hid.contents, main_hidden_in + (size_t)skip * in_stride,
               (size_t)eff_count * in_stride * sizeof(float));
        memset(st->s_ctrl.contents, 0, 16u);
        size_t stop_off = 0u, inv_off = 4u;

        id<MTLCommandBuffer> cmd = sync_command_buffer(linear->queue);
        if (!cmd) { report(error, capacity, @"MTP seed CB creation failed"); return false; }
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) { report(error, capacity, @"MTP seed encoder failed"); return false; }

        // main_x = main_norm(main_proj(main_hidden))
        if (!ds_encode_proj(linear, st, enc, &m->main_proj, st->s_main_hid, 0, st->s_xnorm, 0, eff_count, st->s_ctrl, stop_off, 0ull)) {
            [enc endEncoding]; report(error, capacity, @"MTP main_proj failed"); return false;
        }
        ds_barrier(enc);
        DsRmsShape mns = {m->dim, eff_count, 0u, 0u, m->norm_eps};
        [enc setComputePipelineState:st->p.rms_norm];
        [enc setBytes:&mns length:sizeof(mns) atIndex:0];
        [enc setBuffer:st->s_xnorm offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)m->main_norm_buf offset:0 atIndex:2];
        [enc setBuffer:st->s_xnorm offset:0 atIndex:3];
        [enc setBuffer:st->s_ctrl offset:inv_off atIndex:4];
        [enc setBuffer:st->s_ctrl offset:stop_off atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(eff_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds_barrier(enc);

        for (uint32_t li = 0u; li < m->n_mtp_layers; ++li) {
            const DsV41LayerDesc *L = &layers[li];
            if (!ds_encode_proj(linear, st, enc, &L->wkv, st->s_xnorm, 0, st->s_kv, 0, eff_count, st->s_ctrl, stop_off, 0ull)) {
                [enc endEncoding]; report(error, capacity, @"MTP seed wkv failed"); return false;
            }
            ds_barrier(enc);
            DsKvWriteShape kws = {m->head_dim, m->rope_dim, eff_count, eff_base, 1u, m->window_size, m->kv_mode,
                                  L->kv_norm_off, 0u, eff_base, 0u, 0u, m->norm_eps};
            [enc setComputePipelineState:st->p.kv_norm_rope_write];
            [enc setBytes:&kws length:sizeof(kws) atIndex:0];
            [enc setBuffer:st->s_kv offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->aux_buf offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->inv_freq_buf offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->win_kv_buf offset:0 atIndex:4];
            [enc setBuffer:L->win_scales_buf ? (__bridge id<MTLBuffer>)L->win_scales_buf : st->s_xnorm offset:0 atIndex:5];
            [enc setBuffer:st->s_xnorm offset:0 atIndex:6];
            [enc setBuffer:st->s_xnorm offset:0 atIndex:7];
            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(eff_count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds_barrier(enc);
        }

        [enc endEncoding];
        [cmd commit];
        ++linear->waits;
        [cmd waitUntilCompleted];
        return cmd.status == MTLCommandBufferStatusCompleted;
    }
}

// Run 3-layer DSpark/MTP speculative block (`block_size` draft tokens) + LM head + GPU Markov RNN!
// Supports automatic resume on any MXFP4 MTP expert miss (just like backbone!).
bool emlx_ds_v41_mtp_draft(
    void *handle,
    const DsV41MtpDesc *m,
    const DsV41LayerDesc *layers,
    uint32_t start_layer,
    bool resume_moe,
    bool all_experts_resident,
    uint32_t draft_steps,         // 1..block_size (only runs LM head & Markov for needed drafts!)
    uint32_t committed_pos,       // # tokens already in MTP window_kv_cache (draft starts at committed_pos!)
    uint32_t anchor_token,
    const float *draft_streams_in, // [block_size, hc_mult, dim]
    void *const *slabs,
    size_t slab_count,
    uint32_t *out_stop_layer,
    uint32_t *out_status,         // [n_mtp_layers]
    uint32_t *out_moe_ids,        // [n_mtp_layers * block_size * top_k]
    uint32_t *out_draft_tokens,   // [block_size]
    char *error,
    size_t capacity
) {
    @autoreleasepool {
        if (!handle || !m || !layers || !m->block_size || start_layer >= m->n_mtp_layers) {
            report(error, capacity, @"Invalid DeepSeek-V4.1 MTP draft arguments");
            return false;
        }
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        linear_drain_mtl4_repair(linear);
        EmlxDsState *st = ds_ensure_pipelines(linear, error, capacity);
        if (!st) return false;
        id<MTLDevice> dev = linear->queue.device;

        uint32_t count = m->block_size;
        uint32_t dim = m->dim, hc = m->hc_mult, nh = m->n_heads, hd = m->head_dim;
        uint32_t q_dim = nh * hd;
        uint32_t omid_dim = m->o_groups * m->o_lora_rank;
        uint32_t group_in = (nh / m->o_groups) * hd;
        uint32_t win_valid = committed_pos < m->window_size ? committed_pos : m->window_size;
        uint32_t n_mk_tiles = (m->vocab + 255u) / 256u;
        size_t ctrl_bytes = ((size_t)m->n_mtp_layers + 4u) * sizeof(uint32_t);

        bool ok = true;
        ok &= ds_ensure_buf(dev, &st->s_streams, (size_t)count * hc * dim * 4u, true);
        ok &= ds_ensure_buf(dev, &st->s_pre_a,   (size_t)count * hc * 4u, true);
        ok &= ds_ensure_buf(dev, &st->s_pre_b,   (size_t)count * hc * 4u, true);
        ok &= ds_ensure_buf(dev, &st->s_post,    (size_t)count * hc * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_comb,    (size_t)count * hc * hc * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_rsqrt,   (size_t)count * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_mixes,   (size_t)count * (2u + hc) * hc * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_xnorm,   (size_t)count * dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_qr,      (size_t)count * (m->q_lora_rank > dim ? m->q_lora_rank : dim) * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_q,       (size_t)count * q_dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_kv,      (size_t)count * hd * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_latent,  (size_t)count * hd * 4u, false); // holds draft_kv FP32!
        ok &= ds_ensure_buf(dev, &st->s_o,       (size_t)count * q_dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_omid,    (size_t)count * (omid_dim > dim ? omid_dim : dim) * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_sub,     (size_t)count * dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_gate_logits, (size_t)count * m->n_experts * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_moe_ids,     (size_t)m->n_mtp_layers * count * m->top_k * 4u, true);
        ok &= ds_ensure_buf(dev, &st->s_moe_wts,     (size_t)count * m->top_k * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_moe_sel,     (size_t)count * m->top_k * 24u, false);
        ok &= ds_ensure_buf(dev, &st->s_moe_hid,     (size_t)count * m->top_k * m->inter * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_sh_g,        (size_t)count * m->inter * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_sh_u,        (size_t)count * m->inter * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_sh_out,      (size_t)count * dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_grp_in,      (size_t)count * group_in * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_grp_out,     (size_t)count * m->o_lora_rank * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_logits,      (size_t)count * m->vocab * 4u, true);
        ok &= ds_ensure_buf(dev, &st->s_tiles,       (size_t)n_mk_tiles * 8u, false);
        ok &= ds_ensure_buf(dev, &st->s_out_ids,     (size_t)(count + 4u) * 4u, true);
        ok &= ds_ensure_buf(dev, &st->s_ctrl,        ctrl_bytes, true);
        ok &= ds_ensure_buf(dev, &st->s_qwork,       16u << 20, false);
        if (!ok) { report(error, capacity, @"MTP draft scratch allocation failed"); return false; }

        if (start_layer == 0u && !resume_moe) {
            memcpy(st->s_streams.contents, draft_streams_in, (size_t)count * hc * dim * sizeof(float));
            float *pre_ptr = (float *)st->s_pre_a.contents;
            memset(pre_ptr, 0, (size_t)count * hc * sizeof(float));
            for (uint32_t t = 0u; t < count; ++t) pre_ptr[(size_t)t * hc] = 1.0f;
        }
        uint32_t *out_ids_ptr = (uint32_t *)st->s_out_ids.contents;
        out_ids_ptr[0] = anchor_token;

        uint32_t *ctrl = (uint32_t *)st->s_ctrl.contents;
        memset(ctrl, 0, ctrl_bytes);
        size_t stop_off = (size_t)m->n_mtp_layers * sizeof(uint32_t);
        size_t inv_off  = ((size_t)m->n_mtp_layers + 1u) * sizeof(uint32_t);
        uint64_t stop_gpu = st->s_ctrl.gpuAddress + stop_off;

        bool use_mtl4 = false;
        id<MTLCommandBuffer> cmd3 = nil;
        id<MTLComputeCommandEncoder> enc = nil;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            if (linear->mtl4) {
                EmlxMtl4State *m4 = (EmlxMtl4State *)linear->mtl4;
                m4->u_cursor = 0;
                m4->overflow = false;
                if (mtl4_begin_cb(m4, 0)) {
                    enc = (id<MTLComputeCommandEncoder>)m4->enc_adapter;
                    use_mtl4 = true;
                }
            }
        }
#endif
        if (!use_mtl4) {
            cmd3 = sync_command_buffer(linear->queue);
            if (!cmd3) { report(error, capacity, @"MTP draft CB creation failed"); return false; }
            enc = [cmd3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) { report(error, capacity, @"MTP draft encoder failed"); return false; }
        }
        [enc useResource:st->s_ctrl usage:MTLResourceUsageRead];
        if (slabs && slab_count > 0u) {
            for (size_t si = 0; si < slab_count; ++si) {
                if (slabs[si]) [enc useResource:(__bridge id<MTLBuffer>)slabs[si] usage:MTLResourceUsageRead];
            }
        }

        id<MTLBuffer> pre_cur = st->s_pre_a;
        id<MTLBuffer> pre_alt = st->s_pre_b;

        for (uint32_t li = start_layer; li < m->n_mtp_layers; ++li) {
            const DsV41LayerDesc *L = &layers[li];
            id<MTLBuffer> aux = (__bridge id<MTLBuffer>)L->aux_buf;
            id<MTLBuffer> inv_f = (__bridge id<MTLBuffer>)L->inv_freq_buf;
            bool skip_attn = (li == start_layer && resume_moe);
            uint64_t lstop = (li == start_layer || all_experts_resident) ? 0ull : stop_gpu;

            if (!skip_attn) {
                DsHcShape hcs = {dim, hc, count, m->hc_sinkhorn_iters,
                                 L->hc_attn_base_off, L->hc_attn_scale_off, L->attn_norm_off, 0u,
                                 m->norm_eps, m->hc_eps};
                [enc setComputePipelineState:st->p.hc_pre_norm];
                [enc setBytes:&hcs length:sizeof(hcs) atIndex:0];
                [enc setBuffer:st->s_streams offset:0 atIndex:1];
                [enc setBuffer:pre_cur offset:0 atIndex:2];
                [enc setBuffer:aux offset:0 atIndex:3];
                [enc setBuffer:st->s_rsqrt offset:0 atIndex:4];
                [enc setBuffer:st->s_xnorm offset:0 atIndex:5];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (!ds_encode_proj(linear, st, enc, &L->hc_attn_fn, st->s_streams, 0, st->s_mixes, 0, count, st->s_ctrl, stop_off, lstop)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"MTP hc_attn_fn failed"); return false;
                }
                ds_barrier(enc);

                [enc setComputePipelineState:st->p.hc_sinkhorn];
                [enc setBytes:&hcs length:sizeof(hcs) atIndex:0];
                [enc setBuffer:st->s_mixes offset:0 atIndex:1];
                [enc setBuffer:st->s_rsqrt offset:0 atIndex:2];
                [enc setBuffer:aux offset:0 atIndex:3];
                [enc setBuffer:pre_alt offset:0 atIndex:4];
                [enc setBuffer:st->s_post offset:0 atIndex:5];
                [enc setBuffer:st->s_comb offset:0 atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (!ds_encode_proj(linear, st, enc, &L->wq_a, st->s_xnorm, 0, st->s_qr, 0, count, st->s_ctrl, stop_off, lstop) ||
                    !ds_encode_proj(linear, st, enc, &L->wkv,  st->s_xnorm, 0, st->s_kv, 0, count, st->s_ctrl, stop_off, lstop)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"MTP wq_a/wkv failed"); return false;
                }
                ds_barrier(enc);

                DsRmsShape qns = {m->q_lora_rank, count, L->q_norm_off, 0u, m->norm_eps};
                [enc setComputePipelineState:st->p.rms_norm];
                [enc setBytes:&qns length:sizeof(qns) atIndex:0];
                [enc setBuffer:st->s_qr offset:0 atIndex:1];
                [enc setBuffer:aux offset:0 atIndex:2];
                [enc setBuffer:st->s_qr offset:0 atIndex:3];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:4];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                // Write draft KV (post kv_norm + RoPE at committed_pos..committed_pos+block_size) into s_latent (FP32)!
                DsKvWriteShape dkws = {hd, m->rope_dim, count, committed_pos, 1u, 0u, 0u, L->kv_norm_off,
                                       0u, 0u, 0u, 0u, m->norm_eps};
                [enc setComputePipelineState:st->p.kv_norm_rope_write];
                [enc setBytes:&dkws length:sizeof(dkws) atIndex:0];
                [enc setBuffer:st->s_kv offset:0 atIndex:1];
                [enc setBuffer:aux offset:0 atIndex:2];
                [enc setBuffer:inv_f offset:0 atIndex:3];
                [enc setBuffer:st->s_latent offset:0 atIndex:4];
                [enc setBuffer:st->s_rsqrt offset:0 atIndex:5];
                [enc setBuffer:st->s_rsqrt offset:0 atIndex:6];
                [enc setBuffer:st->s_rsqrt offset:0 atIndex:7];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);

                if (!ds_encode_proj(linear, st, enc, &L->wq_b, st->s_qr, 0, st->s_q, 0, count, st->s_ctrl, stop_off, lstop)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"MTP wq_b failed"); return false;
                }
                ds_barrier(enc);

                uint32_t rope_tg = ((m->rope_dim >> 1) + 31u) & ~31u;
                DsRopeShape qrs = {nh, hd, m->rope_dim, count, committed_pos, 1u, 0u, 0u};
                [enc setComputePipelineState:st->p.rope_heads];
                [enc setBytes:&qrs length:sizeof(qrs) atIndex:0];
                [enc setBuffer:st->s_q offset:0 atIndex:1];
                [enc setBuffer:inv_f offset:0 atIndex:2];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(nh, count, 1) threadsPerThreadgroup:MTLSizeMake(rope_tg, 1, 1)];
                ds_barrier(enc);

                // Bidirectional DSpark attention over [win_kv[0..win_valid], draft_kv[0..count]] + FUSED Inverse RoPE!
                DsAttnShape as = {nh, hd, m->rope_dim, count, committed_pos, m->window_size, 0u, 0u, 0u,
                                  m->kv_mode, L->attn_sink_off, 1u, win_valid, 0u, 0u, 0u, 1.0f / sqrtf((float)hd)};
                [enc setComputePipelineState:(hd == 512u ? st->p.sparse_attn_512 : st->p.sparse_attn_gen)];
                [enc setBytes:&as length:sizeof(as) atIndex:0];
                [enc setBuffer:st->s_q offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->win_kv_buf offset:0 atIndex:2];
                [enc setBuffer:L->win_scales_buf ? (__bridge id<MTLBuffer>)L->win_scales_buf : st->s_rsqrt offset:0 atIndex:3];
                [enc setBuffer:st->s_latent offset:0 atIndex:4]; // draft_kv in FP32!
                [enc setBuffer:st->s_rsqrt offset:0 atIndex:5];
                [enc setBuffer:st->s_topk_idxs offset:0 atIndex:6];
                [enc setBuffer:aux offset:0 atIndex:7];
                [enc setBuffer:inv_f offset:0 atIndex:8];
                [enc setBuffer:st->s_o offset:0 atIndex:9];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:10];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:11];
                [enc setBuffer:st->s_kv offset:0 atIndex:12];
                [enc dispatchThreadgroups:MTLSizeMake(nh, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);

                // Grouped wo_a -> wo_b (uses Metal 4.1 NAX per group when quantized or count >= 4!)
                if (L->wo_a_num_groups == m->o_groups && (count >= 4u || L->wo_a_groups[0].layout.quant_fmt > 0u)) {
                    for (uint32_t g = 0u; g < m->o_groups; ++g) {
                        id<MTLBuffer> x_src = st->s_o;
                        size_t x_src_off = (size_t)g * group_in * sizeof(float);
                        id<MTLBuffer> y_dst = st->s_omid;
                        size_t y_dst_off = (size_t)g * m->o_lora_rank * sizeof(float);
                        if (count > 1u) {
                            DsGroupSliceShape gs = {count, m->o_groups, group_in, g, 1u, 0u};
                            [enc setComputePipelineState:st->p.group_slice];
                            [enc setBytes:&gs length:sizeof(gs) atIndex:0];
                            [enc setBuffer:st->s_o offset:0 atIndex:1];
                            [enc setBuffer:st->s_grp_in offset:0 atIndex:2];
                            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((group_in + 255u) / 256u, count, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            ds_barrier(enc);
                            x_src = st->s_grp_in; x_src_off = 0;
                            y_dst = st->s_grp_out; y_dst_off = 0;
                        }
                        if (!ds_encode_proj(linear, st, enc, &L->wo_a_groups[g],
                                            x_src, x_src_off, y_dst, y_dst_off, count,
                                            st->s_ctrl, stop_off, lstop)) {
                            m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"MTP wo_a group failed"); return false;
                        }
                        if (count > 1u) {
                            ds_barrier(enc);
                            DsGroupSliceShape us = {count, m->o_groups, m->o_lora_rank, g, 0u, 0u};
                            [enc setComputePipelineState:st->p.group_slice];
                            [enc setBytes:&us length:sizeof(us) atIndex:0];
                            [enc setBuffer:st->s_omid offset:0 atIndex:1];
                            [enc setBuffer:st->s_grp_out offset:0 atIndex:2];
                            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                            [enc dispatchThreadgroups:MTLSizeMake((m->o_lora_rank + 255u) / 256u, count, 1)
                                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            ds_barrier(enc);
                        }
                    }
                    if (count == 1u) ds_barrier(enc);
                } else {
                    uint32_t wfmt = (L->wo_a.layout.quant_fmt == 2u) ? 2u
                                  : (L->wo_a.layout.quant_fmt == 1u) ? 1u : L->wo_a.layout.format;
                    DsWoAShape ws = {m->o_groups, m->o_lora_rank, group_in, count, wfmt, 0u};
                    if (wfmt == 2u && (m->o_lora_rank % 4u) == 0u && (group_in % 128u) == 0u) {
                        [enc setComputePipelineState:st->p.wo_a_bf16_r4];
                        [enc setBytes:&ws length:sizeof(ws) atIndex:0];
                        [enc setBuffer:st->s_o offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)L->wo_a.packed offset:L->wo_a.packed_offset atIndex:2];
                        [enc setBuffer:st->s_omid offset:0 atIndex:3];
                        [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((omid_dim + 15u) / 16u, count, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:st->p.wo_a_gen];
                        [enc setBytes:&ws length:sizeof(ws) atIndex:0];
                        [enc setBuffer:st->s_o offset:0 atIndex:1];
                        [enc setBuffer:(__bridge id<MTLBuffer>)L->wo_a.packed offset:L->wo_a.packed_offset atIndex:2];
                        [enc setBuffer:st->s_omid offset:0 atIndex:3];
                        [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(omid_dim, count, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    }
                    ds_barrier(enc);
                }

                if (!ds_encode_proj(linear, st, enc, &L->wo_b, st->s_omid, 0, st->s_sub, 0, count, st->s_ctrl, stop_off, lstop)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"MTP wo_b failed"); return false;
                }
                ds_barrier(enc);

                [enc setComputePipelineState:st->p.hc_post];
                [enc setBytes:&hcs length:sizeof(hcs) atIndex:0];
                [enc setBuffer:st->s_sub offset:0 atIndex:1];
                [enc setBuffer:st->s_streams offset:0 atIndex:2];
                [enc setBuffer:st->s_post offset:0 atIndex:3];
                [enc setBuffer:st->s_comb offset:0 atIndex:4];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:5];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);

                DsHcShape fhcs = {dim, hc, count, m->hc_sinkhorn_iters,
                                  L->hc_ffn_base_off, L->hc_ffn_scale_off, L->ffn_norm_off, 0u,
                                  m->norm_eps, m->hc_eps};
                [enc setComputePipelineState:st->p.hc_pre_norm];
                [enc setBytes:&fhcs length:sizeof(fhcs) atIndex:0];
                [enc setBuffer:st->s_streams offset:0 atIndex:1];
                [enc setBuffer:pre_alt offset:0 atIndex:2];
                [enc setBuffer:aux offset:0 atIndex:3];
                [enc setBuffer:st->s_rsqrt offset:0 atIndex:4];
                [enc setBuffer:st->s_xnorm offset:0 atIndex:5];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (!ds_encode_proj(linear, st, enc, &L->hc_ffn_fn, st->s_streams, 0, st->s_mixes, 0, count, st->s_ctrl, stop_off, lstop)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"MTP hc_ffn_fn failed"); return false;
                }
                ds_barrier(enc);

                [enc setComputePipelineState:st->p.hc_sinkhorn];
                [enc setBytes:&fhcs length:sizeof(fhcs) atIndex:0];
                [enc setBuffer:st->s_mixes offset:0 atIndex:1];
                [enc setBuffer:st->s_rsqrt offset:0 atIndex:2];
                [enc setBuffer:aux offset:0 atIndex:3];
                [enc setBuffer:pre_cur offset:0 atIndex:4];
                [enc setBuffer:st->s_post offset:0 atIndex:5];
                [enc setBuffer:st->s_comb offset:0 atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                if (!ds_encode_proj(linear, st, enc, &L->gate,  st->s_xnorm, 0, st->s_gate_logits, 0, count, st->s_ctrl, stop_off, lstop) ||
                    !ds_encode_proj(linear, st, enc, &L->sh_w1, st->s_xnorm, 0, st->s_sh_g,        0, count, st->s_ctrl, stop_off, lstop) ||
                    !ds_encode_proj(linear, st, enc, &L->sh_w3, st->s_xnorm, 0, st->s_sh_u,        0, count, st->s_ctrl, stop_off, lstop)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"MTP FFN shared/gate failed"); return false;
                }
                ds_barrier(enc);

                DsSwiGluShape sws = {count * m->inter, m->swiglu_limit};
                [enc setComputePipelineState:st->p.clamped_swiglu];
                [enc setBytes:&sws length:sizeof(sws) atIndex:0];
                [enc setBuffer:st->s_sh_g offset:0 atIndex:1];
                [enc setBuffer:st->s_sh_u offset:0 atIndex:2];
                [enc setBuffer:st->s_sh_g offset:0 atIndex:3];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((count * m->inter + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);
                if (!ds_encode_proj(linear, st, enc, &L->sh_w2, st->s_sh_g, 0, st->s_sh_out, 0, count, st->s_ctrl, stop_off, lstop)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"MTP shared w2 failed"); return false;
                }
            }

            // MTP MoE select + indirect MXFP4/gen routed experts + combine + hc_post
            DsMoeShape ms = {m->n_experts, m->top_k, dim, m->inter, count, L->gate_bias_off,
                             L->has_gate_bias, li + 1u, m->score_func, m->norm_topk, 1u, 1u,
                             L->expert_kind, 1u, 0u, 0u, m->route_scale, m->swiglu_limit};
            size_t ids_off = (size_t)li * count * m->top_k * sizeof(uint32_t);
            size_t stat_off = (size_t)li * sizeof(uint32_t);
            [enc setComputePipelineState:st->p.moe_select];
            [enc setBytes:&ms length:sizeof(ms) atIndex:0];
            [enc setBuffer:st->s_gate_logits offset:0 atIndex:1];
            [enc setBuffer:aux offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)L->expert_table_buf offset:0 atIndex:3];
            [enc setBuffer:st->s_moe_ids offset:ids_off atIndex:4];
            [enc setBuffer:st->s_moe_wts offset:0 atIndex:5];
            [enc setBuffer:st->s_moe_sel offset:0 atIndex:6];
            [enc setBuffer:st->s_ctrl offset:stat_off atIndex:7];
            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds_barrier(enc);

            [enc setComputePipelineState:(L->expert_kind == 1u ? st->p.moe_w13_mxfp4 : st->p.moe_w13_gen)];
            [enc setBytes:&ms length:sizeof(ms) atIndex:0];
            [enc setBuffer:st->s_moe_sel offset:0 atIndex:1];
            [enc setBuffer:st->s_xnorm offset:0 atIndex:2];
            [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
            uint32_t g_rows = (L->expert_kind == 1u) ? ((m->inter + 1u) / 2u) : m->inter;
            [enc dispatchThreadgroups:MTLSizeMake(g_rows, count * m->top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds_barrier(enc);

            [enc setComputePipelineState:st->p.moe_w2_gen];
            [enc setBytes:&ms length:sizeof(ms) atIndex:0];
            [enc setBuffer:st->s_moe_sel offset:0 atIndex:1];
            [enc setBuffer:st->s_moe_wts offset:0 atIndex:2];
            [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
            [enc setBuffer:st->s_sh_out offset:0 atIndex:4];
            [enc setBuffer:st->s_sub offset:0 atIndex:5];
            [enc setBuffer:st->s_ctrl offset:inv_off atIndex:6];
            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(dim, count, 1) threadsPerThreadgroup:MTLSizeMake(m->top_k * 32u, 1, 1)];
            ds_barrier(enc);

            DsHcShape fhcs2 = {dim, hc, count, m->hc_sinkhorn_iters, 0u, 0u, 0u, 0u, m->norm_eps, m->hc_eps};
            [enc setComputePipelineState:st->p.hc_post];
            [enc setBytes:&fhcs2 length:sizeof(fhcs2) atIndex:0];
            [enc setBuffer:st->s_sub offset:0 atIndex:1];
            [enc setBuffer:st->s_streams offset:0 atIndex:2];
            [enc setBuffer:st->s_post offset:0 atIndex:3];
            [enc setBuffer:st->s_comb offset:0 atIndex:4];
            [enc setBuffer:st->s_ctrl offset:inv_off atIndex:5];
            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds_barrier(enc);
        }

        // MTP Final hc_pre + out_norm + batched LM head (ONLY `n_steps` rows!) + ZERO-SYNC GPU Markov RNN!
        uint32_t n_steps = (draft_steps > 0u && draft_steps < count) ? draft_steps : count;
        DsHcShape fin = {dim, hc, n_steps, 0u, 0u, 0u, 0u, 0u, m->norm_eps, m->hc_eps};
        [enc setComputePipelineState:st->p.hc_pre_norm];
        [enc setBytes:&fin length:sizeof(fin) atIndex:0];
        [enc setBuffer:st->s_streams offset:0 atIndex:1];
        [enc setBuffer:pre_cur offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)m->out_norm_buf offset:0 atIndex:3];
        [enc setBuffer:st->s_rsqrt offset:0 atIndex:4];
        [enc setBuffer:st->s_xnorm offset:0 atIndex:5];
        [enc setBuffer:st->s_ctrl offset:inv_off atIndex:6];
        [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(n_steps, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        ds_barrier(enc);

        uint64_t head_stop = all_experts_resident ? 0ull : stop_gpu;
        if (!ds_encode_proj(linear, st, enc, &m->lm_head, st->s_xnorm, 0, st->s_logits, 0, n_steps, st->s_ctrl, stop_off, head_stop)) {
            m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"MTP LM head failed"); return false;
        }
        ds_barrier(enc);

        for (uint32_t step = 0u; step < n_steps; ++step) {
            DsMarkovShape mks = {m->vocab, m->markov_rank, step, n_mk_tiles};
            [enc setComputePipelineState:st->p.markov_tiles];
            [enc setBytes:&mks length:sizeof(mks) atIndex:0];
            [enc setBuffer:st->s_logits offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)m->markov_embed_buf offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)m->markov_head_buf offset:0 atIndex:3];
            [enc setBuffer:st->s_out_ids offset:0 atIndex:4];
            [enc setBuffer:st->s_tiles offset:0 atIndex:5];
            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(n_mk_tiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            ds_barrier(enc);

            [enc setComputePipelineState:st->p.markov_pick];
            [enc setBytes:&mks length:sizeof(mks) atIndex:0];
            [enc setBuffer:st->s_tiles offset:0 atIndex:1];
            [enc setBuffer:st->s_out_ids offset:0 atIndex:2];
            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds_barrier(enc);
        }

        if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (@available(macOS 26.0, *)) {
                EmlxMtl4State *m4 = (EmlxMtl4State *)linear->mtl4;
                if (m4->overflow) { m5_mtl4_abort_cb(m4); report(error, capacity, @"MTP Metal 4 uniform overflow"); return false; }
                mtl4_commit_cb(m4, 0, nil);
                if (!mtl4_signal_and_wait(m4, &linear->waits, error, capacity)) return false;
            }
#endif
        } else {
            [enc endEncoding];
            [cmd3 commit];
            ++linear->waits;
            [cmd3 waitUntilCompleted];
            if (cmd3.status != MTLCommandBufferStatusCompleted) {
                report(error, capacity, cmd3.error.localizedDescription ?: @"MTP draft CB failed");
                return false;
            }
        }

        uint32_t stop_val = ctrl[m->n_mtp_layers];
        uint32_t inv_val  = ctrl[m->n_mtp_layers + 1u];
        if (out_stop_layer) *out_stop_layer = stop_val;
        if (out_status) memcpy(out_status, ctrl, (size_t)m->n_mtp_layers * sizeof(uint32_t));
        if (out_moe_ids) {
            memcpy(out_moe_ids, st->s_moe_ids.contents, (size_t)m->n_mtp_layers * count * m->top_k * sizeof(uint32_t));
        }
        if (stop_val == 0u) {
            if (inv_val != 0u) { report(error, capacity, @"Non-finite value in DeepSeek-V4.1 MTP draft"); return false; }
            if (out_draft_tokens) {
                memcpy(out_draft_tokens, out_ids_ptr + 1, (size_t)count * sizeof(uint32_t));
            }
        }
        return true;
    }
}

// ---------------------------------------------------------------------------
// Standard DeepSeek-V3 / V3.2 / V4 Absorbed-Latent MLA + MoE Single-CB Forward
// ---------------------------------------------------------------------------
typedef struct {
    uint32_t is_moe;
    uint32_t expert_kind;
    uint32_t has_shared_expert;
    uint32_t has_q_lora;
    void *aux_buf;
    uint32_t input_norm_off, q_norm_off, kv_norm_off, post_norm_off;
    uint32_t gate_bias_off, has_gate_bias, pad0, pad1;
    void *w_uk_buf;       // [n_heads, kv_rank, qk_nope] F32 (pre-split from kv_b_proj!)
    void *w_uv_buf;       // [n_heads, v_dim, kv_rank] F32 (pre-split from kv_b_proj!)
    void *ckv_cache_buf;  // [max_seq, kv_rank]
    void *ckv_scales_buf; // [max_seq] (INT8 mode)
    void *kpe_cache_buf;  // [max_seq, qk_rope]
    void *expert_table_buf;
    Projection q_a, q_b, kv_a, o_proj;
    Projection dense_w1, dense_w3, dense_w2;
    Projection gate, sh_w1, sh_w3, sh_w2;
} DsV3LayerDesc;

typedef struct {
    uint32_t dim, n_heads, qk_nope, qk_rope;
    uint32_t v_dim, kv_rank, q_lora_rank, dense_inter;
    uint32_t moe_inter, n_experts, top_k, n_group;
    uint32_t topk_group, vocab, score_func, norm_topk;
    uint32_t kv_mode, n_layers, pad0, pad1;
    float norm_eps, attn_scale, route_scale, swiglu_limit;
    void *inv_freq_buf;
    void *final_norm_buf;
    Projection lm_head;
} DsV3ModelDesc;

bool emlx_ds_v3_forward(
    void *handle,
    const DsV3ModelDesc *m,
    const DsV3LayerDesc *layers,
    uint32_t start_layer,
    bool resume_moe,
    uint32_t base_pos,
    uint32_t count,
    const float *x_in,
    void *const *slabs,
    size_t slab_count,
    bool run_head,
    bool emit_greedy,
    uint32_t *out_stop_layer,
    uint32_t *out_status,
    uint32_t *out_moe_ids,
    float *out_logits,
    uint32_t *out_greedy_ids,
    char *error,
    size_t capacity
) {
    @autoreleasepool {
        if (!handle || !m || !layers || !count || start_layer >= m->n_layers) {
            report(error, capacity, @"Invalid DeepSeek-V3 forward arguments");
            return false;
        }
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        linear_drain_mtl4_repair(linear);
        EmlxDsState *st = ds_ensure_pipelines(linear, error, capacity);
        if (!st) return false;
        id<MTLDevice> dev = linear->queue.device;

        uint32_t dim = m->dim, nh = m->n_heads, qk_dim = m->qk_nope + m->qk_rope;
        uint32_t max_inter = m->dense_inter > m->moe_inter ? m->dense_inter : m->moe_inter;
        for (uint32_t li = 0u; li < m->n_layers; ++li) {
            if (layers[li].has_shared_expert && layers[li].sh_w1.rows > max_inter) {
                max_inter = (uint32_t)layers[li].sh_w1.rows;
            }
        }
        uint32_t n_greedy_tiles = (m->vocab + 511u) / 512u;
        size_t ctrl_bytes = ((size_t)m->n_layers + 4u) * sizeof(uint32_t);

        bool ok = true;
        ok &= ds_ensure_buf(dev, &st->s_streams, (size_t)count * dim * 4u, true);
        ok &= ds_ensure_buf(dev, &st->s_xnorm,   (size_t)count * dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_qr,      (size_t)count * (m->q_lora_rank ? m->q_lora_rank : dim) * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_q,       (size_t)count * nh * qk_dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_kv,      (size_t)count * (m->kv_rank + m->qk_rope) * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_v3_qa,   (size_t)count * nh * m->kv_rank * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_v3_qpe,  (size_t)count * nh * m->qk_rope * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_v3_olat, (size_t)count * nh * m->kv_rank * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_o,       (size_t)count * nh * m->v_dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_sub,     (size_t)count * dim * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_sh_g,    (size_t)count * max_inter * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_sh_u,    (size_t)count * max_inter * 4u, false);
        ok &= ds_ensure_buf(dev, &st->s_sh_out,  (size_t)count * dim * 4u, false);
        if (m->n_experts > 0u) {
            ok &= ds_ensure_buf(dev, &st->s_gate_logits, (size_t)count * m->n_experts * 4u, false);
            ok &= ds_ensure_buf(dev, &st->s_moe_ids,     (size_t)m->n_layers * count * m->top_k * 4u, true);
            ok &= ds_ensure_buf(dev, &st->s_moe_wts,     (size_t)count * m->top_k * 4u, false);
            ok &= ds_ensure_buf(dev, &st->s_moe_sel,     (size_t)count * m->top_k * 24u, false);
            ok &= ds_ensure_buf(dev, &st->s_moe_hid,     (size_t)count * m->top_k * m->moe_inter * 4u, false);
        }
        if (run_head) {
            uint32_t head_rows = emit_greedy ? count : 1u;
            ok &= ds_ensure_buf(dev, &st->s_logits,  (size_t)head_rows * m->vocab * 4u, true);
            ok &= ds_ensure_buf(dev, &st->s_tiles,   (size_t)head_rows * n_greedy_tiles * 8u, false);
            ok &= ds_ensure_buf(dev, &st->s_out_ids, (size_t)(count < 16u ? 16u : count) * 4u, true);
        }
        size_t v3_qcols = (size_t)nh * m->v_dim;
        if (dim > v3_qcols) v3_qcols = dim;
        if (max_inter > v3_qcols) v3_qcols = max_inter;
        ok &= ds_ensure_buf(dev, &st->s_ctrl, ctrl_bytes, true);
        ok &= ds_ensure_buf(dev, &st->s_qwork, (size_t)count * v3_qcols * 2u + (16u << 20), false);
        if (!ok) { report(error, capacity, @"DeepSeek-V3 scratch allocation failed"); return false; }

        if (start_layer == 0u && !resume_moe) {
            memcpy(st->s_streams.contents, x_in, (size_t)count * dim * sizeof(float));
        }
        uint32_t *ctrl = (uint32_t *)st->s_ctrl.contents;
        memset(ctrl, 0, ctrl_bytes);
        size_t stop_off = (size_t)m->n_layers * sizeof(uint32_t);
        size_t inv_off  = ((size_t)m->n_layers + 1u) * sizeof(uint32_t);
        uint64_t stop_gpu = st->s_ctrl.gpuAddress + stop_off;

        bool use_mtl4 = false;
        id<MTLCommandBuffer> cmd3 = nil;
        id<MTLComputeCommandEncoder> enc = nil;
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
        if (@available(macOS 26.0, *)) {
            if (linear->mtl4) {
                EmlxMtl4State *m4 = (EmlxMtl4State *)linear->mtl4;
                m4->u_cursor = 0; m4->overflow = false;
                if (mtl4_begin_cb(m4, 0)) {
                    enc = (id<MTLComputeCommandEncoder>)m4->enc_adapter;
                    use_mtl4 = true;
                }
            }
        }
#endif
        if (!use_mtl4) {
            cmd3 = sync_command_buffer(linear->queue);
            if (!cmd3) { report(error, capacity, @"DeepSeek-V3 CB failed"); return false; }
            enc = [cmd3 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) { report(error, capacity, @"DeepSeek-V3 encoder failed"); return false; }
        }
        [enc useResource:st->s_ctrl usage:MTLResourceUsageRead];
        if (slabs && slab_count > 0u) {
            for (size_t si = 0; si < slab_count; ++si) {
                if (slabs[si]) [enc useResource:(__bridge id<MTLBuffer>)slabs[si] usage:MTLResourceUsageRead];
            }
        }

        id<MTLBuffer> inv_f = (__bridge id<MTLBuffer>)m->inv_freq_buf;

        for (uint32_t li = start_layer; li < m->n_layers; ++li) {
            const DsV3LayerDesc *L = &layers[li];
            id<MTLBuffer> aux = (__bridge id<MTLBuffer>)L->aux_buf;
            bool skip_attn = (li == start_layer && resume_moe);

            if (!skip_attn) {
                DsRmsShape ins = {dim, count, L->input_norm_off, 0u, m->norm_eps};
                [enc setComputePipelineState:st->p.rms_norm];
                [enc setBytes:&ins length:sizeof(ins) atIndex:0];
                [enc setBuffer:st->s_streams offset:0 atIndex:1];
                [enc setBuffer:aux offset:0 atIndex:2];
                [enc setBuffer:st->s_xnorm offset:0 atIndex:3];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:4];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);

                // Q & KV_A projections
                if (L->has_q_lora) {
                    if (!ds_encode_proj(linear, st, enc, &L->q_a,  st->s_xnorm, 0, st->s_qr, 0, count, st->s_ctrl, stop_off, stop_gpu) ||
                        !ds_encode_proj(linear, st, enc, &L->kv_a, st->s_xnorm, 0, st->s_kv, 0, count, st->s_ctrl, stop_off, stop_gpu)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"V3 q_a/kv_a failed"); return false;
                    }
                    ds_barrier(enc);
                    DsRmsShape qns = {m->q_lora_rank, count, L->q_norm_off, 0u, m->norm_eps};
                    [enc setComputePipelineState:st->p.rms_norm];
                    [enc setBytes:&qns length:sizeof(qns) atIndex:0];
                    [enc setBuffer:st->s_qr offset:0 atIndex:1];
                    [enc setBuffer:aux offset:0 atIndex:2];
                    [enc setBuffer:st->s_qr offset:0 atIndex:3];
                    [enc setBuffer:st->s_ctrl offset:inv_off atIndex:4];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ds_barrier(enc);
                    if (!ds_encode_proj(linear, st, enc, &L->q_b, st->s_qr, 0, st->s_q, 0, count, st->s_ctrl, stop_off, stop_gpu)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"V3 q_b failed"); return false;
                    }
                } else {
                    if (!ds_encode_proj(linear, st, enc, &L->q_b,  st->s_xnorm, 0, st->s_q,  0, count, st->s_ctrl, stop_off, stop_gpu) ||
                        !ds_encode_proj(linear, st, enc, &L->kv_a, st->s_xnorm, 0, st->s_kv, 0, count, st->s_ctrl, stop_off, stop_gpu)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"V3 q/kv_a failed"); return false;
                    }
                }
                ds_barrier(enc);

                // Write compressed (c_kv, k_pe) AND absorb Q (q_nope @ W_UK^T + RoPE(q_pe))!
                DsV3MlaShape ms = {nh, m->qk_nope, m->qk_rope, m->v_dim, m->kv_rank,
                                   count, base_pos, m->kv_mode, L->kv_norm_off, 0u, m->attn_scale, m->norm_eps};
                [enc setComputePipelineState:st->p.v3_mla_kv_write];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_kv offset:0 atIndex:1];
                [enc setBuffer:aux offset:0 atIndex:2];
                [enc setBuffer:inv_f offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->ckv_cache_buf offset:0 atIndex:4];
                [enc setBuffer:L->ckv_scales_buf ? (__bridge id<MTLBuffer>)L->ckv_scales_buf : st->s_xnorm offset:0 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->kpe_cache_buf offset:0 atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                DsV3HeadMatShape hq = {nh, m->qk_nope, m->kv_rank, qk_dim, m->qk_rope, count, base_pos, 0u};
                [enc setComputePipelineState:st->p.v3_head_proj];
                [enc setBytes:&hq length:sizeof(hq) atIndex:0];
                [enc setBuffer:st->s_q offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->w_uk_buf offset:0 atIndex:2];
                [enc setBuffer:inv_f offset:0 atIndex:3];
                [enc setBuffer:st->s_v3_qa offset:0 atIndex:4];
                [enc setBuffer:st->s_v3_qpe offset:0 atIndex:5];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(nh, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);

                // Absorbed MLA Flash Attention directly over cached (c_kv, k_pe)!
                [enc setComputePipelineState:st->p.v3_mla_flash];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_v3_qa offset:0 atIndex:1];
                [enc setBuffer:st->s_v3_qpe offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->ckv_cache_buf offset:0 atIndex:3];
                [enc setBuffer:L->ckv_scales_buf ? (__bridge id<MTLBuffer>)L->ckv_scales_buf : st->s_xnorm offset:0 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->kpe_cache_buf offset:0 atIndex:5];
                [enc setBuffer:st->s_v3_olat offset:0 atIndex:6];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:7];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(nh, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);

                // Unabsorb per-head output: o_latent @ W_UV[h]^T -> s_o -> o_proj -> residual add!
                DsV3HeadMatShape ho = {nh, m->kv_rank, m->v_dim, m->kv_rank, 0u, count, base_pos, 1u};
                [enc setComputePipelineState:st->p.v3_head_proj];
                [enc setBytes:&ho length:sizeof(ho) atIndex:0];
                [enc setBuffer:st->s_v3_olat offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->w_uv_buf offset:0 atIndex:2];
                [enc setBuffer:inv_f offset:0 atIndex:3];
                [enc setBuffer:st->s_o offset:0 atIndex:4];
                [enc setBuffer:st->s_v3_qpe offset:0 atIndex:5];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(nh, count, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);

                if (!ds_encode_proj(linear, st, enc, &L->o_proj, st->s_o, 0, st->s_sub, 0, count, st->s_ctrl, stop_off, stop_gpu)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"V3 o_proj failed"); return false;
                }
                ds_barrier(enc);

                uint32_t n_el = count * dim;
                [enc setComputePipelineState:st->p.vec_add];
                [enc setBytes:&n_el length:sizeof(n_el) atIndex:0];
                [enc setBuffer:st->s_streams offset:0 atIndex:1];
                [enc setBuffer:st->s_sub offset:0 atIndex:2];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);

                // Post-attention RMSNorm
                DsRmsShape pns = {dim, count, L->post_norm_off, 0u, m->norm_eps};
                [enc setComputePipelineState:st->p.rms_norm];
                [enc setBytes:&pns length:sizeof(pns) atIndex:0];
                [enc setBuffer:st->s_streams offset:0 atIndex:1];
                [enc setBuffer:aux offset:0 atIndex:2];
                [enc setBuffer:st->s_xnorm offset:0 atIndex:3];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:4];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);

                if (!L->is_moe) {
                    // Dense FFN (first_k_dense_replace)
                    if (!ds_encode_proj(linear, st, enc, &L->dense_w1, st->s_xnorm, 0, st->s_sh_g, 0, count, st->s_ctrl, stop_off, stop_gpu) ||
                        !ds_encode_proj(linear, st, enc, &L->dense_w3, st->s_xnorm, 0, st->s_sh_u, 0, count, st->s_ctrl, stop_off, stop_gpu)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"V3 dense FFN w1/w3 failed"); return false;
                    }
                    ds_barrier(enc);
                    DsSwiGluShape sws = {count * m->dense_inter, m->swiglu_limit};
                    [enc setComputePipelineState:st->p.clamped_swiglu];
                    [enc setBytes:&sws length:sizeof(sws) atIndex:0];
                    [enc setBuffer:st->s_sh_g offset:0 atIndex:1];
                    [enc setBuffer:st->s_sh_u offset:0 atIndex:2];
                    [enc setBuffer:st->s_sh_g offset:0 atIndex:3];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((count * m->dense_inter + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ds_barrier(enc);
                    if (!ds_encode_proj(linear, st, enc, &L->dense_w2, st->s_sh_g, 0, st->s_sub, 0, count, st->s_ctrl, stop_off, stop_gpu)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"V3 dense FFN w2 failed"); return false;
                    }
                    ds_barrier(enc);
                    [enc setComputePipelineState:st->p.vec_add];
                    [enc setBytes:&n_el length:sizeof(n_el) atIndex:0];
                    [enc setBuffer:st->s_streams offset:0 atIndex:1];
                    [enc setBuffer:st->s_sub offset:0 atIndex:2];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ds_barrier(enc);
                    continue;
                }

                // MoE router + optional shared expert
                if (!ds_encode_proj(linear, st, enc, &L->gate, st->s_xnorm, 0, st->s_gate_logits, 0, count, st->s_ctrl, stop_off, stop_gpu)) {
                    m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"V3 MoE gate failed"); return false;
                }
                if (L->has_shared_expert) {
                    if (!ds_encode_proj(linear, st, enc, &L->sh_w1, st->s_xnorm, 0, st->s_sh_g, 0, count, st->s_ctrl, stop_off, stop_gpu) ||
                        !ds_encode_proj(linear, st, enc, &L->sh_w3, st->s_xnorm, 0, st->s_sh_u, 0, count, st->s_ctrl, stop_off, stop_gpu)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"V3 shared w1/w3 failed"); return false;
                    }
                    ds_barrier(enc);
                    uint32_t sh_inter = (uint32_t)L->sh_w1.rows;
                    DsSwiGluShape sws = {count * sh_inter, m->swiglu_limit};
                    [enc setComputePipelineState:st->p.clamped_swiglu];
                    [enc setBytes:&sws length:sizeof(sws) atIndex:0];
                    [enc setBuffer:st->s_sh_g offset:0 atIndex:1];
                    [enc setBuffer:st->s_sh_u offset:0 atIndex:2];
                    [enc setBuffer:st->s_sh_g offset:0 atIndex:3];
                    [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((count * sh_inter + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    ds_barrier(enc);
                    if (!ds_encode_proj(linear, st, enc, &L->sh_w2, st->s_sh_g, 0, st->s_sh_out, 0, count, st->s_ctrl, stop_off, stop_gpu)) {
                        m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"V3 shared w2 failed"); return false;
                    }
                }
                ds_barrier(enc);
            }

            if (L->is_moe) {
                DsMoeShape ms = {m->n_experts, m->top_k, dim, m->moe_inter, count, L->gate_bias_off,
                                 L->has_gate_bias, li + 1u, m->score_func, m->norm_topk, m->n_group, m->topk_group,
                                 L->expert_kind, L->has_shared_expert, 0u, 0u, m->route_scale, m->swiglu_limit};
                size_t ids_off = (size_t)li * count * m->top_k * sizeof(uint32_t);
                size_t stat_off = (size_t)li * sizeof(uint32_t);
                [enc setComputePipelineState:st->p.moe_select];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_gate_logits offset:0 atIndex:1];
                [enc setBuffer:aux offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)L->expert_table_buf offset:0 atIndex:3];
                [enc setBuffer:st->s_moe_ids offset:ids_off atIndex:4];
                [enc setBuffer:st->s_moe_wts offset:0 atIndex:5];
                [enc setBuffer:st->s_moe_sel offset:0 atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stat_off atIndex:7];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);

                [enc setComputePipelineState:(L->expert_kind == 0u ? st->p.moe_w13_u3 : L->expert_kind == 1u ? st->p.moe_w13_mxfp4 : st->p.moe_w13_gen)];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_moe_sel offset:0 atIndex:1];
                [enc setBuffer:st->s_xnorm offset:0 atIndex:2];
                [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                uint32_t g_rows = (L->expert_kind <= 1u) ? ((m->moe_inter + 1u) / 2u) : m->moe_inter;
                [enc dispatchThreadgroups:MTLSizeMake(g_rows, count * m->top_k, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                ds_barrier(enc);

                [enc setComputePipelineState:(L->expert_kind == 0u ? st->p.moe_w2_u3 : st->p.moe_w2_gen)];
                [enc setBytes:&ms length:sizeof(ms) atIndex:0];
                [enc setBuffer:st->s_moe_sel offset:0 atIndex:1];
                [enc setBuffer:st->s_moe_wts offset:0 atIndex:2];
                [enc setBuffer:st->s_moe_hid offset:0 atIndex:3];
                [enc setBuffer:st->s_sh_out offset:0 atIndex:4];
                [enc setBuffer:st->s_sub offset:0 atIndex:5];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:6];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:7];
                uint32_t w2_rows = (L->expert_kind == 0u) ? ((dim + 3u) / 4u) : dim;
                [enc dispatchThreadgroups:MTLSizeMake(w2_rows, count, 1) threadsPerThreadgroup:MTLSizeMake(m->top_k * 32u, 1, 1)];
                ds_barrier(enc);

                uint32_t n_el = count * dim;
                [enc setComputePipelineState:st->p.vec_add];
                [enc setBytes:&n_el length:sizeof(n_el) atIndex:0];
                [enc setBuffer:st->s_streams offset:0 atIndex:1];
                [enc setBuffer:st->s_sub offset:0 atIndex:2];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_el + 255u) / 256u, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                ds_barrier(enc);
            }
        }

        if (run_head) {
            DsRmsShape fns = {dim, count, 0u, 0u, m->norm_eps};
            [enc setComputePipelineState:st->p.rms_norm];
            [enc setBytes:&fns length:sizeof(fns) atIndex:0];
            [enc setBuffer:st->s_streams offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)m->final_norm_buf offset:0 atIndex:2];
            [enc setBuffer:st->s_xnorm offset:0 atIndex:3];
            [enc setBuffer:st->s_ctrl offset:inv_off atIndex:4];
            [enc setBuffer:st->s_ctrl offset:stop_off atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            ds_barrier(enc);

            uint32_t head_rows = emit_greedy ? count : 1u;
            size_t head_x_off = emit_greedy ? 0u : ((size_t)(count - 1u) * dim * sizeof(float));
            if (!ds_encode_proj(linear, st, enc, &m->lm_head, st->s_xnorm, head_x_off, st->s_logits, 0, head_rows, st->s_ctrl, stop_off, stop_gpu)) {
                m5_abort_encoder(enc, use_mtl4, linear->mtl4); report(error, capacity, @"V3 LM head failed"); return false;
            }
            if (emit_greedy) {
                ds_barrier(enc);
                DsGreedyShape gs = {m->vocab, n_greedy_tiles, count, 0u};
                [enc setComputePipelineState:st->p.greedy_tiles];
                [enc setBytes:&gs length:sizeof(gs) atIndex:0];
                [enc setBuffer:st->s_logits offset:0 atIndex:1];
                [enc setBuffer:st->s_tiles offset:0 atIndex:2];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(n_greedy_tiles, count, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                ds_barrier(enc);
                [enc setComputePipelineState:st->p.greedy_pick];
                [enc setBytes:&gs length:sizeof(gs) atIndex:0];
                [enc setBuffer:st->s_tiles offset:0 atIndex:1];
                [enc setBuffer:st->s_out_ids offset:0 atIndex:2];
                [enc setBuffer:st->s_ctrl offset:inv_off atIndex:3];
                [enc setBuffer:st->s_ctrl offset:stop_off atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        if (use_mtl4) {
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
            if (@available(macOS 26.0, *)) {
                EmlxMtl4State *m4 = (EmlxMtl4State *)linear->mtl4;
                if (m4->overflow) { m5_mtl4_abort_cb(m4); report(error, capacity, @"V3 Metal 4 uniform overflow"); return false; }
                mtl4_commit_cb(m4, 0, nil);
                if (!mtl4_signal_and_wait(m4, &linear->waits, error, capacity)) return false;
            }
#endif
        } else {
            [enc endEncoding];
            [cmd3 commit];
            ++linear->waits;
            [cmd3 waitUntilCompleted];
            if (cmd3.status != MTLCommandBufferStatusCompleted) {
                report(error, capacity, cmd3.error.localizedDescription ?: @"V3 CB failed");
                return false;
            }
        }

        uint32_t stop_val = ctrl[m->n_layers];
        uint32_t inv_val  = ctrl[m->n_layers + 1u];
        if (out_stop_layer) *out_stop_layer = stop_val;
        if (out_status) memcpy(out_status, ctrl, (size_t)m->n_layers * sizeof(uint32_t));
        if (out_moe_ids && m->n_experts > 0u) {
            memcpy(out_moe_ids, st->s_moe_ids.contents, (size_t)m->n_layers * count * m->top_k * sizeof(uint32_t));
        }
        if (stop_val == 0u) {
            if (inv_val != 0u) { report(error, capacity, @"Non-finite value in DeepSeek-V3 forward"); return false; }
            if (run_head) {
                if (emit_greedy && out_greedy_ids) memcpy(out_greedy_ids, st->s_out_ids.contents, (size_t)count * sizeof(uint32_t));
                else if (!emit_greedy && out_logits) memcpy(out_logits, st->s_logits.contents, (size_t)m->vocab * sizeof(float));
            }
        }
        return true;
    }
}

// ---------------------------------------------------------------------------
// Clean Metal Buffer Lifecycle Helpers for src/deepseek.rs
// ---------------------------------------------------------------------------
void *emlx_ds_alloc_buf(void *handle, size_t bytes, bool shared) {
    @autoreleasepool {
        if (!handle) return NULL;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        size_t sz = bytes < 256u ? 256u : ((bytes + 255u) & ~(size_t)255u);
        MTLResourceOptions opts = (shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate)
                                | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> buf = [linear->queue.device newBufferWithLength:sz options:opts];
        if (!buf) return NULL;
        if (shared) memset(buf.contents, 0, sz);
        return (__bridge_retained void *)buf;
    }
}

void *emlx_ds_upload_buf(void *handle, const void *data, size_t bytes) {
    @autoreleasepool {
        if (!handle || !data || !bytes) return NULL;
        EmlxLinear *linear = (__bridge EmlxLinear *)handle;
        size_t sz = bytes < 256u ? 256u : ((bytes + 255u) & ~(size_t)255u);
        id<MTLBuffer> buf = [linear->queue.device newBufferWithLength:sz
            options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
        if (!buf) return NULL;
        memcpy(buf.contents, data, bytes);
        if (sz > bytes) memset((uint8_t *)buf.contents + bytes, 0, sz - bytes);
        return (__bridge_retained void *)buf;
    }
}

bool emlx_ds_write_buf(void *buf_ptr, size_t offset, const void *data, size_t bytes) {
    if (!buf_ptr || !data || !bytes) return false;
    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)buf_ptr;
    if (offset + bytes > buf.length || buf.storageMode != MTLStorageModeShared) return false;
    memcpy((uint8_t *)buf.contents + offset, data, bytes);
    return true;
}

uint64_t emlx_ds_buf_gpu_addr(void *buf_ptr) {
    if (!buf_ptr) return 0ull;
    return ((__bridge id<MTLBuffer>)buf_ptr).gpuAddress;
}

void emlx_ds_free_buf(void *buf_ptr) {
    @autoreleasepool {
        if (!buf_ptr) return;
        id<MTLBuffer> buf = (__bridge_transfer id<MTLBuffer>)buf_ptr;
        mtl4_untrack_buffer(buf);
        (void)buf;
    }
}
