//! Raw HIP runtime FFI and the C ABI of our kernels. Every `unsafe` block here is a direct HIP runtime call.
//!
//! This is the only module of the crate that may contain `unsafe` (spec S11-R011; listed in
//! `ai-docs/unsafe-allowlist.txt`). The safe API is [`crate::Hip`].
#![allow(unsafe_code)] // HIP runtime calls; each unsafe block carries a SAFETY comment

use std::os::raw::{c_char, c_int, c_void};

use crate::{RopeCfg, RowSel};

/// A HIP stream handle (`hipStream_t`).
pub(crate) type HipStream = *mut c_void;

// SAFETY: every declaration below is implemented by hip/kernels.hip (or hip/stub.c without ROCm); the signatures are
// kept in step with those C definitions and every call site passes pointers it owns for the stated lengths.
unsafe extern "C" {
    pub(crate) fn strata_hip_device_count() -> c_int;
    pub(crate) fn strata_hip_device_info(
        dev: c_int,
        name: *mut c_char,
        name_len: c_int,
        total: *mut usize,
        free_bytes: *mut usize,
    ) -> c_int;
    pub(crate) fn strata_hip_error_string(code: c_int) -> *const c_char;
    pub(crate) fn strata_hip_stream_create(out: *mut *mut c_void) -> c_int;
    pub(crate) fn strata_hip_stream_destroy(stream: HipStream) -> c_int;
    pub(crate) fn strata_hip_pub_words3(
        regions: *const PubRegion,
        counts: *mut c_void,
        layer_off: c_int,
        n_expert: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_route_pub(
        w: *const f32,
        x: *const f32,
        logits: *mut f32,
        n_in: c_int,
        n: c_int,
        k: c_int,
        norm: c_int,
        probs: *mut f32,
        ids: *mut i32,
        wts: *mut f32,
        regions: *const PubRegion,
        counts: *mut c_void,
        layer_off: c_int,
        n_expert: c_int,
        done: *mut u32,
        w2: *const f32,
        y2: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_pub_words(
        src: *const i32,
        dst: *mut i32,
        n: c_int,
        flag: *mut u32,
        gen_: u32,
        counts: *mut u32,
        layer_off: c_int,
        n_expert: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_sum_quant3(
        xn: *const f32,
        gate: *const f32,
        e: c_int,
        h: c_int,
        out: *mut f32,
        flags: c_int,
        d8: *mut u16,
        q8: *mut i8,
        q81: *mut c_void,
        kd: *mut f32,
        kq: *mut i8,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_quantize_triple(
        x: *const f32,
        n: c_int,
        flags: c_int,
        d8: *mut u16,
        q8: *mut i8,
        q81: *mut c_void,
        kd: *mut f32,
        kq: *mut i8,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_combine_join_gate(
        out: *mut f32,
        tmp: *const f32,
        wts: *const f32,
        used: c_int,
        e: c_int,
        stmp: *const f32,
        z: *const f32,
        y: *const f32,
        flag: *const u32,
        want: u32,
        err: *mut u32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_combine_pairs_gate(
        out: *mut f32,
        tmp: *const f32,
        wts: *const f32,
        used: c_int,
        e: c_int,
        n: c_int,
        stmp: *const f32,
        z: *const f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mmvq_pair_pre(
        ty: c_int,
        w1: *const c_void,
        w2: *const c_void,
        xq: *const c_void,
        y1: *mut f32,
        y2: *mut f32,
        n_in: c_int,
        n_out: c_int,
        n_out2: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mmvq_triple_pre(
        ty: c_int,
        w1: *const c_void,
        w2: *const c_void,
        w3: *const c_void,
        xq: *const c_void,
        y1: *mut f32,
        y2: *mut f32,
        y3: *mut f32,
        n_in: c_int,
        n1: c_int,
        n2: c_int,
        n3: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_up_silu_q80(
        x: *const f32,
        rank: c_int,
        scale: f32,
        w: *const c_void,
        y: *mut f32,
        n_out: c_int,
        stream: *mut c_void,
    ) -> c_int;
    pub(crate) fn strata_hip_silu_scale_q81(
        x: *mut f32,
        n: c_int,
        scale: f32,
        q81: *mut c_void,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_up_sum_inject(
        w: *const c_void,
        xq: *const c_void,
        xn: *const f32,
        out: *mut f32,
        e: c_int,
        h: c_int,
        rank: c_int,
        inj_w: *const c_void,
        y_inj: *mut f32,
        inj_rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_stream_sync(stream: HipStream) -> c_int;
    pub(crate) fn strata_hip_event_create(out: *mut *mut c_void) -> c_int;
    pub(crate) fn strata_hip_event_destroy(ev: *mut c_void) -> c_int;
    pub(crate) fn strata_hip_event_record(ev: *mut c_void, stream: HipStream) -> c_int;
    pub(crate) fn strata_hip_stream_wait_event(stream: HipStream, ev: *mut c_void) -> c_int;
    pub(crate) fn strata_hip_event_sync(ev: *mut c_void) -> c_int;
    pub(crate) fn strata_hip_malloc(p: *mut *mut c_void, bytes: usize) -> c_int;
    pub(crate) fn strata_hip_host_alloc(
        p: *mut *mut c_void,
        bytes: usize,
        coherent: c_int,
    ) -> c_int;
    pub(crate) fn strata_hip_host_free(p: *mut c_void) -> c_int;
    pub(crate) fn strata_hip_free(p: *mut c_void) -> c_int;
    pub(crate) fn strata_hip_memset(
        p: *mut c_void,
        value: c_int,
        bytes: usize,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_memcpy_h2d(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_memcpy_d2h(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        stream: HipStream,
    ) -> c_int;

    pub(crate) fn strata_hip_q8_1_bytes(n_in: c_int, ncols: c_int) -> usize;
    pub(crate) fn strata_hip_quantize_q8_1_native(
        x: *const f32,
        scratch: *mut c_void,
        n_in: c_int,
        ncols: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_silu_mul_quantize_q8_1(
        gate: *const f32,
        up: *const f32,
        scratch: *mut c_void,
        n_in: c_int,
        ncols: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mmvq_pre(
        ty: c_int,
        weights: *const c_void,
        xq: *const c_void,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ncols: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mmvq_f32(
        ty: c_int,
        weights: *const c_void,
        x: *const f32,
        scratch: *mut c_void,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ncols: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_rms_norm_fast_rows(
        x: *const f32,
        w: *const f32,
        n: c_int,
        eps: f32,
        out: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_router_fast_rows(
        logits: *const f32,
        n: c_int,
        k: c_int,
        norm: c_int,
        probs: *mut f32,
        ids: *mut i32,
        wts: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_f32_fast_pair_rows(
        w: *const f32,
        w2: *const f32,
        x: *const f32,
        y: *mut f32,
        y2: *mut f32,
        n_in: c_int,
        n_out: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_f32_fast_rows(
        w: *const f32,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_bf16_silu_fast_rows(
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        rows: c_int,
        scale: f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_bf16_fast_rows(
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_f16_fast_rows(
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_dequant_supported(kind: c_int) -> c_int;
    pub(crate) fn strata_hip_dequant_f16(
        kind: c_int,
        w: *const c_void,
        out: *mut c_void,
        total: usize,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_f32_to_f16(
        x: *const f32,
        out: *mut c_void,
        n: usize,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_blas_create(out: *mut *mut c_void, stream: HipStream) -> c_int;
    pub(crate) fn strata_hip_blas_destroy(h: *mut c_void);
    pub(crate) fn strata_hip_gemm_f16(
        h: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        a: *const c_void,
        b: *const c_void,
        c: *mut c_void,
    ) -> c_int;
    pub(crate) fn strata_hip_mmvq_supported(ty: c_int) -> c_int;
    pub(crate) fn strata_hip_mmvq_ids_supported(ty: c_int) -> c_int;
    pub(crate) fn strata_hip_mmvq_ids_f32(
        ty: c_int,
        weights: *const c_void,
        x: *const f32,
        broadcast: c_int,
        scratch: *mut c_void,
        ids: *const i32,
        id_stride: c_int,
        id_slot: c_int,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ntok: c_int,
        per_expert_bytes: usize,
        stream: HipStream,
    ) -> c_int;

    pub(crate) fn strata_hip_embed(
        kind: c_int,
        table: *const c_void,
        e: c_int,
        tokens: *const i32,
        n: c_int,
        out: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_rms_norm(
        x: *const f32,
        w: *const f32,
        n: c_int,
        eps: f32,
        out: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_qk_norm_rope(
        x: *const f32,
        gain: *const f32,
        n_head: c_int,
        hd: c_int,
        n_rot: c_int,
        eps: f32,
        pos: c_int,
        theta_scale: f32,
        sections: *const c_int,
        out: *mut f32,
        rc: *const RopeCfg,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_rope(
        x: *const f32,
        n_head: c_int,
        hd: c_int,
        n_rot: c_int,
        pos: c_int,
        theta_scale: f32,
        interleaved: c_int,
        out: *mut f32,
        rc: *const RopeCfg,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_kv_append(
        k: *const f32,
        v: *const f32,
        kc: *mut f32,
        vc: *mut f32,
        ks: *mut f32,
        vs: *mut f32,
        nkv: c_int,
        hd: c_int,
        pos: c_int,
        kfmt: c_int,
        vfmt: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_attention(
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        gate: *const f32,
        cells: *const c_int,
        n_pos: c_int,
        n_head: c_int,
        nkv: c_int,
        hd: c_int,
        scores: *mut f32,
        out: *mut f32,
        kmode: c_int,
        vmode: c_int,
        kscale: *const f32,
        vscale: *const f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_conv(
        state: *mut f32,
        qkv: *const f32,
        w: *const f32,
        out: *mut f32,
        channels: c_int,
        kernel: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_l2(
        x: *mut f32,
        rows: c_int,
        cols: c_int,
        eps: f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_scale(
        x: *mut f32,
        n: c_int,
        scale: f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_delta(
        state: *mut f32,
        q: *const f32,
        k: *const f32,
        v: *const f32,
        g: *const f32,
        beta: *const f32,
        out: *mut f32,
        n_v: c_int,
        n_k: c_int,
        hd: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_norm_gate(
        o: *const f32,
        z: *const f32,
        norm: *const f32,
        eps: f32,
        n_v: c_int,
        hd: c_int,
        sigmoid_gate: c_int,
        out: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_copy_at(
        src: *const f32,
        dst: *mut f32,
        at: c_int,
        n: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_indexer_append(
        raw: *mut f32,
        k: *const f32,
        pos: c_int,
        dim: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_indexer_pool(
        raw: *const f32,
        first: c_int,
        ratio: c_int,
        dim: c_int,
        blocks: c_int,
        out: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_indexer_scores(
        qn: *const f32,
        pooled: *const f32,
        n_blocks: c_int,
        n_head: c_int,
        dim: c_int,
        scores: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_indexer_scores_rows(
        qn: *const f32,
        pooled: *const f32,
        cells0: c_int,
        ratio: c_int,
        rows: c_int,
        n_head: c_int,
        dim: c_int,
        scores: *mut f32,
        stride: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_qsa_select_rows(
        scores: *const f32,
        cells: *mut c_int,
        cells0: c_int,
        ratio: c_int,
        width: c_int,
        rows: c_int,
        stride: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_attention_cell_rows(
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        gate: *const f32,
        cells: *const c_int,
        width: c_int,
        n_head: c_int,
        nkv: c_int,
        hd: c_int,
        scores: *mut f32,
        out: *mut f32,
        rows: c_int,
        kmode: c_int,
        vmode: c_int,
        kscale: *const f32,
        vscale: *const f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_qsa_select(
        scores: *const f32,
        n_blocks: c_int,
        ratio: c_int,
        whole: c_int,
        rest: c_int,
        rem: c_int,
        budget: c_int,
        cells: *mut c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_ple_gates(
        key: *const f32,
        query: *const f32,
        e: c_int,
        h: c_int,
        scale: f32,
        gates: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_ple_gated(
        value: *const f32,
        gates: *const f32,
        e: c_int,
        h: c_int,
        gated: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_ple_conv(
        hist: *mut f32,
        normalized: *const f32,
        w: *const f32,
        out: *mut f32,
        dh: c_int,
        kern: c_int,
        dil: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_ple_add(
        res: *mut f32,
        gated: *const f32,
        conv: *const f32,
        dh: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_repeat(
        x: *const f32,
        n: c_int,
        times: c_int,
        out: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_norm(
        res: *const f32,
        norm: *const f32,
        e: c_int,
        h: c_int,
        eps: f32,
        xn: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_silu_scale(
        x: *mut f32,
        n: c_int,
        scale: f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_sum(
        xn: *const f32,
        gate: *const f32,
        e: c_int,
        h: c_int,
        out: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_combine(
        res: *mut f32,
        block_out: *const f32,
        inject: *const f32,
        e: c_int,
        h: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_split_qgate(
        qfull: *const f32,
        q: *mut f32,
        gate: *mut f32,
        n_head: c_int,
        hd: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_router(
        logits: *const f32,
        n: c_int,
        k: c_int,
        norm: c_int,
        probs: *mut f32,
        ids: *mut i32,
        wts: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_q8k_rows(
        ty: c_int,
        w: *const u8,
        xd: *const f32,
        xq: *const i8,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel: *const RowSel,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_q8k_pair_rows(
        ty: c_int,
        w1: *const u8,
        w2: *const u8,
        xd: *const f32,
        xq: *const i8,
        y1: *mut f32,
        y2: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel1: *const RowSel,
        sel2: *const RowSel,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_q80act_rows(
        ty: c_int,
        w: *const u8,
        xd: *const u16,
        xq: *const i8,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel: *const RowSel,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_mxfp4_group(
        w: *const u8,
        per_expert: usize,
        xd: *const u16,
        xq: *const i8,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        groups: *const i32,
        n_groups: c_int,
        acts: c_int,
        x_stride: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_q8_0_rows(
        w: *const u8,
        xd: *const u16,
        xq: *const i8,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel: *const RowSel,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_f32_rows(
        w: *const f32,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel: *const RowSel,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_f16_rows(
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel: *const RowSel,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_bf16_rows(
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        sel: *const RowSel,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_attention_rows(
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        gate: *const f32,
        cells: *const c_int,
        n_pos0: c_int,
        n_head: c_int,
        nkv: c_int,
        hd: c_int,
        scores: *mut f32,
        score_stride: c_int,
        out: *mut f32,
        rows: c_int,
        kh: *const f32,
        vh: *const f32,
        ring: c_int,
        win_start: c_int,
        kmode: c_int,
        vmode: c_int,
        kscale: *const f32,
        vscale: *const f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_kv_append_rows_win(
        k: *const f32,
        v: *const f32,
        kring: *mut f32,
        vring: *mut f32,
        khost: *mut f32,
        vhost: *mut f32,
        nkv: c_int,
        hd: c_int,
        pos0: c_int,
        rows: c_int,
        ring: c_int,
        kfmt: c_int,
        vfmt: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hadamard_rows(
        x: *const f32,
        signs: *const f32,
        width: c_int,
        block: c_int,
        hd: c_int,
        nk: c_int,
        rep: c_int,
        scale: f32,
        out: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_norm_had_q8(
        x: *const f32,
        res: *const f32,
        gain: *const f32,
        eps: f32,
        signs: *const f32,
        width: c_int,
        block: c_int,
        raw: *mut f32,
        sum_out: *mut f32,
        y: *mut c_void,
        rows: c_int,
        q128: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_had_q8(
        x: *const f32,
        signs: *const f32,
        width: c_int,
        block: c_int,
        hd: c_int,
        nk: c_int,
        rep: c_int,
        y: *mut c_void,
        rows: c_int,
        q128: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_silu_had_q8(
        gate: *const f32,
        up: *const f32,
        signs: *const f32,
        width: c_int,
        block: c_int,
        y: *mut c_void,
        rows: c_int,
        q128: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mmq(
        ty: c_int,
        weights: *const c_void,
        x_q8_1: *const c_void,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ntok: c_int,
        partial: *mut f32,
        split_max: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_concat_rows(
        a: *const f32,
        b: *const f32,
        e: c_int,
        rows: c_int,
        out: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mmq128_pre(
        ty: c_int,
        weights: *const c_void,
        x_q128: *const c_void,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ntok: c_int,
        partial: *mut f32,
        split_max: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mmq128(
        ty: c_int,
        weights: *const c_void,
        x: *const f32,
        scratch: *mut c_void,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        ntok: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_rms_norm_rows(
        x: *const f32,
        w: *const f32,
        n: c_int,
        eps: f32,
        out: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_qk_norm_rope_rows(
        x: *const f32,
        gain: *const f32,
        n_head: c_int,
        hd: c_int,
        n_rot: c_int,
        eps: f32,
        pos0: c_int,
        pos_step: c_int,
        theta_scale: f32,
        sections: *const c_int,
        out: *mut f32,
        rows: c_int,
        rc: *const RopeCfg,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_kv_append_rows(
        k: *const f32,
        v: *const f32,
        kc: *mut f32,
        vc: *mut f32,
        ks: *mut f32,
        vs: *mut f32,
        nkv: c_int,
        hd: c_int,
        pos0: c_int,
        rows: c_int,
        kfmt: c_int,
        vfmt: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_count_routes(
        ids: *const i32,
        rows: c_int,
        k: c_int,
        n_expert: c_int,
        counts: *mut u32,
        layer_off: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_router_rows(
        logits: *const f32,
        n: c_int,
        k: c_int,
        norm: c_int,
        probs: *mut f32,
        ids: *mut i32,
        wts: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_axpy_weight_dev(
        out: *mut f32,
        tmp: *const f32,
        wts: *const f32,
        slot: c_int,
        wts_stride: c_int,
        n: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_bucket_build(
        ids: *const i32,
        np: c_int,
        n_exp: c_int,
        tile_expert: *mut i32,
        tile_pairs: *mut i32,
        ntiles: *mut i32,
        stream: HipStream,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn strata_hip_bucket_matvec(
        ty: c_int,
        w_base: *const u8,
        per_expert: usize,
        eptrs: *const *const u8,
        xd: *const f32,
        xq: *const i8,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        pair_div: c_int,
        np: c_int,
        tile_expert: *const i32,
        tile_pairs: *const i32,
        ntiles: *const i32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_combine_pairs(
        out: *mut f32,
        tmp: *const f32,
        wts: *const f32,
        used: c_int,
        e: c_int,
        n: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_rope_rows(
        x: *const f32,
        n_head: c_int,
        hd: c_int,
        n_rot: c_int,
        pos0: c_int,
        theta_scale: f32,
        interleaved: c_int,
        out: *mut f32,
        rows: c_int,
        rc: *const RopeCfg,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_add_bias_rows(
        a: *mut f32,
        b: *const f32,
        n: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_axpy_silu_gate(
        out: *mut f32,
        tmp: *const f32,
        z: *const f32,
        n: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_conv_rows(
        state: *mut f32,
        qkv: *const f32,
        w: *const f32,
        out: *mut f32,
        channels: c_int,
        kernel: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_l2_rows(
        x: *mut f32,
        heads: c_int,
        cols: c_int,
        eps: f32,
        stride: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_scale_rows(
        x: *mut f32,
        n: c_int,
        scale: f32,
        stride: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_delta_rows_chunk(
        state: *mut f32,
        conv: *const f32,
        q_off: c_int,
        k_off: c_int,
        v_off: c_int,
        stride: c_int,
        g: *const f32,
        beta: *const f32,
        out: *mut f32,
        n_v: c_int,
        n_k: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_delta_rows_x4(
        state: *mut f32,
        conv: *const f32,
        q_off: c_int,
        k_off: c_int,
        v_off: c_int,
        stride: c_int,
        g: *const f32,
        beta: *const f32,
        out: *mut f32,
        n_v: c_int,
        n_k: c_int,
        rows: c_int,
        snap: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_delta_rows_snap(
        state: *mut f32,
        conv: *const f32,
        q_off: c_int,
        k_off: c_int,
        v_off: c_int,
        stride: c_int,
        g: *const f32,
        beta: *const f32,
        out: *mut f32,
        n_v: c_int,
        n_k: c_int,
        rows: c_int,
        snap: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_delta_rows(
        state: *mut f32,
        conv: *const f32,
        q_off: c_int,
        k_off: c_int,
        v_off: c_int,
        stride: c_int,
        g: *const f32,
        beta: *const f32,
        out: *mut f32,
        n_v: c_int,
        n_k: c_int,
        hd: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_norm_gate_rows(
        o: *const f32,
        z: *const f32,
        norm: *const f32,
        eps: f32,
        n_v: c_int,
        hd: c_int,
        sigmoid_gate: c_int,
        out: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_split_qgate_rows(
        qfull: *const f32,
        q: *mut f32,
        gate: *mut f32,
        n_head: c_int,
        hd: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_repeat_rows(
        x: *const f32,
        n: c_int,
        times: c_int,
        out: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_norm_rows(
        res: *const f32,
        norm: *const f32,
        e: c_int,
        h: c_int,
        eps: f32,
        xn: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_sum_q81(
        xn: *const f32,
        gate: *const f32,
        e: c_int,
        h: c_int,
        out: *mut f32,
        q81: *mut c_void,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_combine_norm_q81_rows(
        res: *mut f32,
        block_out: *const f32,
        inject: *const f32,
        norm: *const f32,
        e: c_int,
        h: c_int,
        eps: f32,
        xn: *mut f32,
        q81: *mut c_void,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_combine_norm_rows(
        res: *mut f32,
        block_out: *const f32,
        inject: *const f32,
        norm: *const f32,
        e: c_int,
        h: c_int,
        eps: f32,
        xn: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_sum_inject(
        xn: *const f32,
        gate: *const f32,
        e: c_int,
        h: c_int,
        out: *mut f32,
        w: *const u16,
        y_inj: *mut f32,
        n_out: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_relu_sq_clamped(
        v: *mut f32,
        n: c_int,
        inv: f32,
        clamp: f32,
        stream: HipStream,
    ) -> c_int;
    /// S19-R128's exhaustive check (`expf_tests`); test-only.
    #[cfg(test)]
    pub(crate) fn strata_hip_expf_check(
        lo: u32,
        stride: u32,
        count: u64,
        out: *mut u64,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_sum_rows(
        xn: *const f32,
        gate: *const f32,
        e: c_int,
        h: c_int,
        out: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_hc_combine_rows(
        res: *mut f32,
        block_out: *const f32,
        inject: *const f32,
        e: c_int,
        h: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_ple_gates_rows(
        key: *const f32,
        query: *const f32,
        e: c_int,
        h: c_int,
        scale: f32,
        gates: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_ple_gated_rows(
        value: *const f32,
        gates: *const f32,
        e: c_int,
        h: c_int,
        gated: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_ple_conv_rows(
        hist: *mut f32,
        normalized: *const f32,
        w: *const f32,
        out: *mut f32,
        dh: c_int,
        kern: c_int,
        dil: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_indexer_append_rows(
        raw: *mut f32,
        k: *const f32,
        pos0: c_int,
        dim: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_silu_mul(
        gate: *mut f32,
        up: *const f32,
        n: c_int,
        stream: HipStream,
    ) -> c_int;
    #[allow(dead_code)]
    pub(crate) fn strata_hip_gdn_gates(
        braw: *const f32,
        araw: *const f32,
        dt: *const f32,
        a: *const f32,
        beta: *mut f32,
        g: *mut f32,
        nv: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_silu_mul_quant(
        gate: *mut f32,
        up: *const f32,
        n: c_int,
        d: *mut u16,
        qs: *mut i8,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_up_mask(
        gate: *mut f32,
        up: *const f32,
        n: c_int,
        tau: f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_up_mask_counts(out: *mut u64, reset: c_int) -> c_int;
    pub(crate) fn strata_hip_silu_scale_quant(
        x: *mut f32,
        n: c_int,
        scale: f32,
        d: *mut u16,
        qs: *mut i8,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_l2_scale_rows(
        x: *mut f32,
        heads: c_int,
        cols: c_int,
        eps: f32,
        stride: c_int,
        rows: c_int,
        nscale: c_int,
        scale: f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_bf16_pair_rows(
        w1: *const u16,
        w2: *const u16,
        x: *const f32,
        y1: *mut f32,
        y2: *mut f32,
        n_in: c_int,
        n_out: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_conv_gates(
        state: *mut f32,
        qkv: *const f32,
        cw: *const f32,
        conv_out: *mut f32,
        channels: c_int,
        kernel: c_int,
        rows: c_int,
        braw: *const f32,
        araw: *const f32,
        dt: *const f32,
        a: *const f32,
        beta: *mut f32,
        g: *mut f32,
        nv: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_conv_gates_l2(
        state: *mut f32,
        qkv: *const f32,
        cw: *const f32,
        conv_out: *mut f32,
        channels: c_int,
        kernel: c_int,
        braw: *const f32,
        araw: *const f32,
        dt: *const f32,
        a: *const f32,
        beta: *mut f32,
        g: *mut f32,
        nv: c_int,
        l2_heads: c_int,
        l2_eps: f32,
        l2_nscale: c_int,
        l2_scale: f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gdn_delta_norm_gate_q81(
        state: *mut f32,
        conv: *const f32,
        q_off: c_int,
        k_off: c_int,
        v_off: c_int,
        stride: c_int,
        g: *const f32,
        beta: *const f32,
        z: *const f32,
        normw: *const f32,
        eps: f32,
        sigmoid_gate: c_int,
        out: *mut f32,
        q81: *mut c_void,
        n_v: c_int,
        n_k: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_fill_zero(a: *mut f32, n: c_int, stream: HipStream) -> c_int;
    pub(crate) fn strata_hip_cpu_join(
        a: *mut f32,
        y: *const f32,
        flag: *const u32,
        want: u32,
        err: *mut u32,
        n: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_add_inplace(
        a: *mut f32,
        b: *const f32,
        n: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_moe_combine(
        dn: *const f32,
        bias: *const f32,
        ids: *const i32,
        wts: *const f32,
        mixed: *const f32,
        out: *mut f32,
        used: c_int,
        e: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_swiglu_oai_ids(
        gu: *const f32,
        gate_b: *const f32,
        up_b: *const f32,
        ids: *const i32,
        used: c_int,
        nff: c_int,
        act: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_attention_sink(
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        sinks: *const f32,
        n_pos0: c_int,
        n_head: c_int,
        nkv: c_int,
        hd: c_int,
        scores: *mut f32,
        score_stride: c_int,
        out: *mut f32,
        rows: c_int,
        n_swa: c_int,
        attn_scale: f32,
        kmode: c_int,
        vmode: c_int,
        kscale: *const f32,
        vscale: *const f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_route_ds2(
        logits: *const f32,
        bias: *const f32,
        n: c_int,
        k: c_int,
        sigmoid: c_int,
        groups: c_int,
        group_used: c_int,
        norm: c_int,
        scale: f32,
        ids: *mut i32,
        wts: *mut f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mla_q(
        q: *const f32,
        qn: *mut f32,
        qpe: *mut f32,
        n_head: c_int,
        nope: c_int,
        rp: c_int,
        rows: c_int,
        rc: *const RopeCfg,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mla_cache_rows(
        kv: *const f32,
        norm_w: *const f32,
        kc: *mut f32,
        base: c_int,
        kl: c_int,
        rp: c_int,
        eps: f32,
        rows: c_int,
        rc: *const RopeCfg,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mla_attention_split(
        qa: *const f32,
        qpe: *const f32,
        kc: *const f32,
        n: c_int,
        n_head: c_int,
        kl: c_int,
        rp: c_int,
        part: *mut f32,
        lat: *mut f32,
        scale: f32,
        rows: c_int,
        kmode: c_int,
        kscale: *const f32,
        cells: *const i32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mla_attention(
        qa: *const f32,
        qpe: *const f32,
        kc: *const f32,
        n_pos0: c_int,
        n_head: c_int,
        kl: c_int,
        rp: c_int,
        scores: *mut f32,
        score_stride: c_int,
        lat: *mut f32,
        scale: f32,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_grouped_supported(ty: c_int) -> c_int;
    pub(crate) fn strata_hip_group_max_tiles(n_pairs: c_int, experts: c_int) -> c_int;
    pub(crate) fn strata_hip_group_build(
        ids: *const i32,
        n_pairs: c_int,
        experts: c_int,
        perm: *mut i32,
        tiles: *mut c_void,
        n_tiles: *mut i32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_quantize_q8_1(
        x: *const f32,
        scratch: *mut c_void,
        n_in: c_int,
        ncols: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mmvq_grouped(
        ty: c_int,
        w: *const c_void,
        table: *const *const c_void,
        per_expert: usize,
        x_q8_1: *const c_void,
        x_div: c_int,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        perm: *const i32,
        tiles: *const c_void,
        n_tiles: *const i32,
        max_tiles: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_swiglu_oai_pairs(
        gate: *const f32,
        up: *const f32,
        gate_b: *const f32,
        up_b: *const f32,
        ids: *const i32,
        n_pairs: c_int,
        nff: c_int,
        act: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_moe_combine_rows(
        dn: *const f32,
        bias: *const f32,
        ids: *const i32,
        wts: *const f32,
        mixed: *const f32,
        out: *mut f32,
        used: c_int,
        e: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mamba2_conv(
        zxbcdt: *const f32,
        conv_w: *const f32,
        conv_b: *const f32,
        state: *mut f32,
        conv_out: *mut f32,
        di: c_int,
        cd: c_int,
        kernel: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_mamba2_scan(
        zxbcdt: *const f32,
        conv_out: *const f32,
        dt_b: *const f32,
        a: *const f32,
        dd: *const f32,
        s: *mut f32,
        y: *mut f32,
        di: c_int,
        cd: c_int,
        ds: c_int,
        nh: c_int,
        ng: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_group_rms_norm(
        y: *const f32,
        w: *const f32,
        out: *mut f32,
        gw: c_int,
        ng: c_int,
        eps: f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_kda_step(
        conv_out: *const f32,
        g_raw: *const f32,
        dt_b: *const f32,
        a: *const f32,
        beta_raw: *const f32,
        s: *mut f32,
        out: *mut f32,
        n_head: c_int,
        di: c_int,
        dk: c_int,
        bound: f32,
        eps: f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_kda_out(
        out: *const f32,
        o_norm: *const f32,
        og: *const f32,
        normed: *mut f32,
        n_head: c_int,
        dk: c_int,
        eps: f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_head_sigmoid_gate(
        att: *mut f32,
        gl: *const f32,
        n_head: c_int,
        vd: c_int,
        rows: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gelu_mul(
        g: *mut f32,
        u: *const f32,
        n: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_gelu_mul_fused(
        gu: *const f32,
        out: *mut f32,
        ff: c_int,
        used: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_rope_neox_tab(
        x: *const f32,
        out: *mut f32,
        n_head: c_int,
        hd: c_int,
        n_rot: c_int,
        tab: *const f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_scale_wts(
        wts: *mut f32,
        ids: *const i32,
        scale: *const f32,
        used: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_attention_split(
        q: *const f32,
        kc: *const f32,
        vc: *const f32,
        sinks: *const f32,
        gate: *const f32,
        n_pos0: c_int,
        n_head: c_int,
        nkv: c_int,
        hd: c_int,
        part: *mut f32,
        stride: c_int,
        out: *mut f32,
        rows: c_int,
        n_swa: c_int,
        attn_scale: f32,
        kmode: c_int,
        vmode: c_int,
        kscale: *const f32,
        vscale: *const f32,
        wmma_min_rows: c_int,
        wmma_sub: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_kv_pack_rows(
        src: *const f32,
        kc: *mut std::ffi::c_void,
        ks: *mut f32,
        w: c_int,
        pos0: c_int,
        rows: c_int,
        kmode: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_layer_norm_bias(
        x: *const f32,
        w: *const f32,
        b: *const f32,
        n: c_int,
        eps: f32,
        out: *mut f32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_idx_select(
        iq: *const f32,
        ik: *const f32,
        wts: *const f32,
        n: c_int,
        n_head: c_int,
        hd: c_int,
        scale: f32,
        k: c_int,
        scores: *mut f32,
        cells: *mut i32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_scale_all(x: *mut f32, s: f32, n: c_int, stream: HipStream) -> c_int;
    pub(crate) fn strata_hip_relu_sq(x: *mut f32, n: c_int, stream: HipStream) -> c_int;
    pub(crate) fn strata_hip_lfm2_conv(
        bcx: *const f32,
        conv_w: *const f32,
        state: *mut f32,
        y: *mut f32,
        e: c_int,
        l: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_axpy_weight(
        out: *mut f32,
        tmp: *const f32,
        w: f32,
        n: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_argmax(
        x: *const f32,
        n: c_int,
        out: *mut i32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_logits_topk_scratch_ints(n: c_int) -> c_int;
    pub(crate) fn strata_hip_logits_topk(
        x: *const f32,
        n: c_int,
        k: c_int,
        scratch: *mut i32,
        out: *mut i32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_quantize_q8_0(
        x: *const f32,
        d: *mut u16,
        qs: *mut i8,
        n: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_silu_mul_quantize_q8_k(
        gate: *mut f32,
        up: *const f32,
        d: *mut f32,
        qs: *mut i8,
        n: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_set_any_order(on: c_int) -> c_int;
    #[cfg(test)]
    pub(crate) fn strata_hip_set_small_k_rows(on: c_int) -> c_int;
    #[cfg(test)]
    pub(crate) fn strata_hip_set_q6k_row16(on: c_int) -> c_int;
    pub(crate) fn strata_hip_expert_split(
        ids: *const i32,
        wts: *const f32,
        host_bits: *const u8,
        k: c_int,
        used: c_int,
        out: *mut i32,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_quantize_q8_k(
        x: *const f32,
        d: *mut f32,
        qs: *mut i8,
        n: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_q8k(
        ty: c_int,
        w: *const u8,
        xd: *const f32,
        xq: *const i8,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_q8_0(
        w: *const u8,
        xd: *const u16,
        xq: *const i8,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_f32(
        w: *const f32,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_f16(
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        stream: HipStream,
    ) -> c_int;
    pub(crate) fn strata_hip_matvec_bf16(
        w: *const u16,
        x: *const f32,
        y: *mut f32,
        n_in: c_int,
        n_out: c_int,
        stream: HipStream,
    ) -> c_int;
}

/// The argument-validation codes of `hip/include/strata/kernels/validate.h` (S11-R011). They are not `hipError_t`
/// values: [`crate::Hip`] maps `2001..=2011` to `HipError::Invalid` with the operation and the C text.
#[cfg(test)]
mod validation_codes {
    pub(super) const NULL: i32 = 2001;
    pub(super) const POSITIVE: i32 = 2002;
    pub(super) const NON_NEGATIVE: i32 = 2003;
    pub(super) const RANGE: i32 = 2004;
    pub(super) const ALIGNMENT: i32 = 2008;
    pub(super) const KIND: i32 = 2007;
    pub(super) const STRIDE: i32 = 2006;
}

/// The C ABI is a public boundary: every entry point refuses a null pointer, a negative or zero count where one is
/// needed, an unknown kind and a bad stride with a stable code, before it launches anything. These tests call the raw
/// ABI (no device is opened; every case is refused on the host).
#[cfg(test)]
mod tests {
    use super::{validation_codes as code, *};
    use std::ffi::CStr;

    /// True when the real kernels (`kernels.hip`) are linked: the stub (`stub.c`) names itself in the text of its own code.
    /// This is a property of the build, not of the machine: no device is needed.
    fn real_backend() -> bool {
        // SAFETY: the C wrapper returns a NUL-terminated static string for any code.
        let p = unsafe { strata_hip_error_string(crate::MISSING) };
        if p.is_null() {
            return true;
        }
        // SAFETY: non-null and NUL-terminated per the C ABI.
        let text = unsafe { CStr::from_ptr(p) };
        !text.to_string_lossy().contains("backend not built")
    }

    // covers S11-R013: what `check` maps to `HipError::Missing` is what every call of the stub returns, and nothing the kernels do
    #[test]
    fn a_call_of_the_stub_says_that_the_backend_is_missing() {
        // SAFETY: a null stream and a zero size: the kernels refuse the null pointer, the stub reads nothing.
        let code = unsafe { strata_hip_malloc(std::ptr::null_mut(), 0) };
        assert_eq!(code == crate::MISSING, !real_backend(), "{code}");
    }

    // Non-null dangling pointers: every call below is refused on the host before any dereference.
    const P: *const f32 = std::ptr::dangling::<f32>();
    const PM: *mut f32 = std::ptr::dangling_mut::<f32>();

    #[test]
    fn a_null_pointer_is_refused() {
        if !real_backend() {
            return;
        }
        // SAFETY: every pointer below is either null or a dangling non-null value; each call is refused on the host
        // before the kernel launcher runs.
        unsafe {
            assert_eq!(
                strata_hip_rms_norm(std::ptr::null(), P, 8, 1e-6, PM, std::ptr::null_mut()),
                code::NULL
            );
            assert_eq!(
                strata_hip_rope(
                    P,
                    1,
                    8,
                    8,
                    0,
                    1.0,
                    0,
                    PM,
                    std::ptr::null(),
                    std::ptr::null_mut()
                ),
                code::NULL
            );
            let sel = std::ptr::null();
            assert_eq!(
                strata_hip_matvec_q8_0_rows(
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    PM,
                    32,
                    1,
                    sel,
                    std::ptr::null_mut()
                ),
                code::NULL
            );
        }
    }

    #[test]
    fn a_zero_or_negative_count_is_refused() {
        if !real_backend() {
            return;
        }
        // SAFETY: as above: the count is refused before any pointer is dereferenced.
        unsafe {
            assert_eq!(
                strata_hip_rms_norm(P, P, 0, 1e-6, PM, std::ptr::null_mut()),
                code::POSITIVE
            );
            assert_eq!(
                strata_hip_rms_norm(P, P, -4, 1e-6, PM, std::ptr::null_mut()),
                code::POSITIVE
            );
            assert_eq!(
                strata_hip_fill_zero(PM, -1, std::ptr::null_mut()),
                code::NON_NEGATIVE
            );
        }
    }

    #[test]
    fn an_unknown_kind_or_format_is_refused() {
        if !real_backend() {
            return;
        }
        // SAFETY: the kind is checked before the switch and before any pointer is read.
        unsafe {
            assert_eq!(
                strata_hip_embed(
                    9,
                    P as *const std::ffi::c_void,
                    8,
                    P as *const i32,
                    1,
                    PM,
                    std::ptr::null_mut()
                ),
                code::KIND
            );
            assert_eq!(
                strata_hip_kv_append(
                    P,
                    P,
                    PM,
                    PM,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    1,
                    8,
                    0,
                    7,
                    0,
                    std::ptr::null_mut()
                ),
                code::KIND
            );
        }
    }

    #[test]
    fn an_unaligned_or_out_of_range_shape_is_refused() {
        if !real_backend() {
            return;
        }
        // SAFETY: the shapes are refused before the launch; the pointers are dangling but never read.
        unsafe {
            let d = PM as *mut u16;
            let q = PM as *mut i8;
            assert_eq!(
                strata_hip_quantize_q8_0(P, d, q, 33, std::ptr::null_mut()),
                code::ALIGNMENT
            );
            assert_eq!(
                strata_hip_attention(
                    P,
                    P,
                    P,
                    std::ptr::null(),
                    std::ptr::null(),
                    1,
                    1,
                    1,
                    300,
                    PM,
                    PM,
                    0,
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null_mut()
                ),
                code::RANGE
            );
        }
    }

    // covers S27-R018, S11-R011: the grouped MXFP4 launch; `null` is the pointer argument left out, by its place among them
    #[test]
    fn a_grouped_mxfp4_launch_checks_its_arguments() {
        if !real_backend() {
            return;
        }
        // three blocks a row, five rows: 255 bytes an expert
        type Form = (c_int, c_int);
        let form = |(acts, x_stride): Form,
                    null: Option<usize>,
                    per_expert: usize,
                    n_in: c_int,
                    n_out: c_int,
                    n: c_int| {
            let at = |i: usize| {
                if null == Some(i) {
                    std::ptr::null_mut()
                } else {
                    PM
                }
            };
            // SAFETY: as above: each call below is refused on the host, before the pointers are read.
            unsafe {
                strata_hip_matvec_mxfp4_group(
                    at(0) as *const u8,
                    per_expert,
                    at(1) as *const u16,
                    at(2) as *const i8,
                    at(3),
                    n_in,
                    n_out,
                    at(4) as *const i32,
                    n,
                    acts,
                    x_stride,
                    std::ptr::null_mut(),
                )
            }
        };
        for acts in [0, 2, 3, 5, -1, c_int::MIN] {
            let r = form((acts, 96), None, 255, 96, 5, 1);
            assert_eq!(r, code::RANGE, "groups of {acts}");
        }
        // one activation for all of them is for groups of one alone
        for (acts, x_stride) in [(4, 0), (4, 95), (1, 95), (1, 192), (1, -96)] {
            let r = form((acts, x_stride), None, 255, 96, 5, 1);
            assert_eq!(r, code::STRIDE, "groups of {acts}, stride {x_stride}");
        }
        let call =
            |null, per_expert, n_in, n_out, n| form((4, n_in), null, per_expert, n_in, n_out, n);
        for i in 0..5 {
            assert_eq!(call(Some(i), 255, 96, 5, 1), code::NULL, "pointer {i}");
        }
        for v in [0, -1, c_int::MIN] {
            assert_eq!(call(None, 255, v, 5, 1), code::POSITIVE, "{v} inputs");
            assert_eq!(call(None, 255, 96, v, 1), code::POSITIVE, "{v} rows");
            assert_eq!(call(None, 255, 96, 5, v), code::POSITIVE, "{v} groups");
        }
        for n_in in [1, 31, 33, 95] {
            assert_eq!(call(None, 255, n_in, 5, 1), code::ALIGNMENT, "{n_in}");
        }
        assert_eq!(call(None, 254, 96, 5, 1), code::STRIDE);
        assert_eq!(call(None, 0, 96, 5, 1), code::STRIDE);
        // more than 32 bits hold
        assert_eq!(
            call(None, u32::MAX as usize, 1 << 20, 1 << 20, 1),
            code::STRIDE
        );
    }
}

/// One region of a multi-publish launch (`strata_hip_pub_words3`): the layout is mirrored in `kernels.hip`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct PubRegion {
    pub src: *const c_void,
    pub dst: *mut c_void,
    pub flag: *mut c_void,
    pub n: c_int,
    pub gen_: u32,
}

impl Default for PubRegion {
    fn default() -> Self {
        Self {
            src: std::ptr::null(),
            dst: std::ptr::null_mut(),
            flag: std::ptr::null_mut(),
            n: 0,
            gen_: 0,
        }
    }
}
