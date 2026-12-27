//! Cache-blocked 6x16 AVX2+FMA batched GEMM kernels (`Q8_64`, `Q4_64`, `F32`, and SDPA).
//!
//! Fuses quantized weight dequantization and an in-register 8x8 transpose directly into a
//! 32-byte-aligned L1d-resident `[kc, 16]` stack panel (`16 KiB` at `KC = 256`), with
//! `NR_BLOCK = 64` L2 blocking over `x` — zero heap allocations and zero redundant re-packing.

const GEMM_KC: usize = 256;
const GEMM_NR_BLOCK: usize = 64;

#[repr(C, align(32))]
struct AlignedPanelB([f32; GEMM_KC * 16]);

/// In-register 8x8 f32 transpose storing 8 rows of 8 floats into a `[kc, 16]` panel
/// at `dst + {0..7} * 16` (caller guarantees 32-byte alignment of `dst`).
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn transpose_8x8_ps_store(
    r0: std::arch::x86_64::__m256,
    r1: std::arch::x86_64::__m256,
    r2: std::arch::x86_64::__m256,
    r3: std::arch::x86_64::__m256,
    r4: std::arch::x86_64::__m256,
    r5: std::arch::x86_64::__m256,
    r6: std::arch::x86_64::__m256,
    r7: std::arch::x86_64::__m256,
    dst: *mut f32,
) {
    use std::arch::x86_64::*;
    let t0 = _mm256_unpacklo_ps(r0, r1);
    let t1 = _mm256_unpackhi_ps(r0, r1);
    let t2 = _mm256_unpacklo_ps(r2, r3);
    let t3 = _mm256_unpackhi_ps(r2, r3);
    let t4 = _mm256_unpacklo_ps(r4, r5);
    let t5 = _mm256_unpackhi_ps(r4, r5);
    let t6 = _mm256_unpacklo_ps(r6, r7);
    let t7 = _mm256_unpackhi_ps(r6, r7);

    let s0 = _mm256_shuffle_ps::<0x44>(t0, t2);
    let s1 = _mm256_shuffle_ps::<0xEE>(t0, t2);
    let s2 = _mm256_shuffle_ps::<0x44>(t1, t3);
    let s3 = _mm256_shuffle_ps::<0xEE>(t1, t3);
    let s4 = _mm256_shuffle_ps::<0x44>(t4, t6);
    let s5 = _mm256_shuffle_ps::<0xEE>(t4, t6);
    let s6 = _mm256_shuffle_ps::<0x44>(t5, t7);
    let s7 = _mm256_shuffle_ps::<0xEE>(t5, t7);

    _mm256_store_ps(dst, _mm256_permute2f128_ps::<0x20>(s0, s4));
    _mm256_store_ps(dst.add(16), _mm256_permute2f128_ps::<0x20>(s1, s5));
    _mm256_store_ps(dst.add(32), _mm256_permute2f128_ps::<0x20>(s2, s6));
    _mm256_store_ps(dst.add(48), _mm256_permute2f128_ps::<0x20>(s3, s7));
    _mm256_store_ps(dst.add(64), _mm256_permute2f128_ps::<0x31>(s0, s4));
    _mm256_store_ps(dst.add(80), _mm256_permute2f128_ps::<0x31>(s1, s5));
    _mm256_store_ps(dst.add(96), _mm256_permute2f128_ps::<0x31>(s2, s6));
    _mm256_store_ps(dst.add(112), _mm256_permute2f128_ps::<0x31>(s3, s7));
}

macro_rules! avx2_fma_k_step {
    ($pb:ident, $u:expr, $( ($pa:ident, $c0:ident, $c1:ident) ),+ ) => {{
        let b0 = _mm256_load_ps($pb.add($u * 16));
        let b1 = _mm256_load_ps($pb.add($u * 16 + 8));
        $(
            let av = _mm256_broadcast_ss(&*$pa.add($u));
            $c0 = _mm256_fmadd_ps(av, b0, $c0);
            $c1 = _mm256_fmadd_ps(av, b1, $c1);
        )+
    }};
}

macro_rules! define_avx2_fma_kernel {
    ($name:ident, $( ($idx:expr, $pa:ident, $c0:ident, $c1:ident) ),+ ) => {
        #[target_feature(enable = "avx2,fma")]
        #[inline]
        #[allow(clippy::too_many_arguments)]
        unsafe fn $name(
            a_ptr: *const f32,
            lda: usize,
            b_ptr: *const f32,
            kc: usize,
            c_ptr: *mut f32,
            ldc: usize,
            nb: usize,
            accumulate: bool,
            bias_ptr: *const f32,
        ) {
            use std::arch::x86_64::*;
            $(
                let (mut $c0, mut $c1) = if accumulate {
                    let row_c = c_ptr.add($idx * ldc);
                    if nb == 16 {
                        (_mm256_loadu_ps(row_c), _mm256_loadu_ps(row_c.add(8)))
                    } else {
                        let mut tmp = [0.0f32; 16];
                        std::ptr::copy_nonoverlapping(row_c, tmp.as_mut_ptr(), nb);
                        (
                            _mm256_loadu_ps(tmp.as_ptr()),
                            _mm256_loadu_ps(tmp.as_ptr().add(8)),
                        )
                    }
                } else {
                    (_mm256_setzero_ps(), _mm256_setzero_ps())
                };
            )+

            $( let mut $pa = a_ptr.add($idx * lda); )+
            let mut pb = b_ptr;
            let mut k = kc;

            while k >= 4 {
                avx2_fma_k_step!(pb, 0, $( ($pa, $c0, $c1) ),+);
                avx2_fma_k_step!(pb, 1, $( ($pa, $c0, $c1) ),+);
                avx2_fma_k_step!(pb, 2, $( ($pa, $c0, $c1) ),+);
                avx2_fma_k_step!(pb, 3, $( ($pa, $c0, $c1) ),+);
                $( $pa = $pa.add(4); )+
                pb = pb.add(64);
                k -= 4;
            }
            while k > 0 {
                avx2_fma_k_step!(pb, 0, $( ($pa, $c0, $c1) ),+);
                $( $pa = $pa.add(1); )+
                pb = pb.add(16);
                k -= 1;
            }

            if !bias_ptr.is_null() {
                let (bv0, bv1) = if nb == 16 {
                    (_mm256_loadu_ps(bias_ptr), _mm256_loadu_ps(bias_ptr.add(8)))
                } else {
                    let mut tmp = [0.0f32; 16];
                    std::ptr::copy_nonoverlapping(bias_ptr, tmp.as_mut_ptr(), nb);
                    (
                        _mm256_loadu_ps(tmp.as_ptr()),
                        _mm256_loadu_ps(tmp.as_ptr().add(8)),
                    )
                };
                $(
                    $c0 = _mm256_add_ps($c0, bv0);
                    $c1 = _mm256_add_ps($c1, bv1);
                )+
            }

            if nb == 16 {
                $(
                    let row_c = c_ptr.add($idx * ldc);
                    _mm256_storeu_ps(row_c, $c0);
                    _mm256_storeu_ps(row_c.add(8), $c1);
                )+
            } else {
                let mut tmp = [0.0f32; 16];
                $(
                    _mm256_storeu_ps(tmp.as_mut_ptr(), $c0);
                    _mm256_storeu_ps(tmp.as_mut_ptr().add(8), $c1);
                    std::ptr::copy_nonoverlapping(tmp.as_ptr(), c_ptr.add($idx * ldc), nb);
                )+
            }
        }
    };
}

define_avx2_fma_kernel!(
    kernel_6x16_avx2,
    (0, pa0, c00, c01),
    (1, pa1, c10, c11),
    (2, pa2, c20, c21),
    (3, pa3, c30, c31),
    (4, pa4, c40, c41),
    (5, pa5, c50, c51)
);
define_avx2_fma_kernel!(
    kernel_5x16_avx2,
    (0, pa0, c00, c01),
    (1, pa1, c10, c11),
    (2, pa2, c20, c21),
    (3, pa3, c30, c31),
    (4, pa4, c40, c41)
);
define_avx2_fma_kernel!(
    kernel_4x16_avx2,
    (0, pa0, c00, c01),
    (1, pa1, c10, c11),
    (2, pa2, c20, c21),
    (3, pa3, c30, c31)
);
define_avx2_fma_kernel!(
    kernel_3x16_avx2,
    (0, pa0, c00, c01),
    (1, pa1, c10, c11),
    (2, pa2, c20, c21)
);
define_avx2_fma_kernel!(kernel_2x16_avx2, (0, pa0, c00, c01), (1, pa1, c10, c11));
define_avx2_fma_kernel!(kernel_1x16_avx2, (0, pa0, c00, c01));

#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_panel_avx2(
    x_ptr: *const f32,
    t: usize,
    in_dim: usize,
    k0: usize,
    kc: usize,
    b_panel: *const f32,
    out_ptr: *mut f32,
    out_dim: usize,
    r: usize,
    nb: usize,
    accumulate: bool,
    bias_ptr: *const f32,
) {
    let mut ti = 0;
    while ti + 6 <= t {
        kernel_6x16_avx2(
            x_ptr.add(ti * in_dim + k0),
            in_dim,
            b_panel,
            kc,
            out_ptr.add(ti * out_dim + r),
            out_dim,
            nb,
            accumulate,
            bias_ptr,
        );
        ti += 6;
    }
    let rem = t - ti;
    if rem > 0 {
        let a = x_ptr.add(ti * in_dim + k0);
        let c = out_ptr.add(ti * out_dim + r);
        match rem {
            5 => kernel_5x16_avx2(a, in_dim, b_panel, kc, c, out_dim, nb, accumulate, bias_ptr),
            4 => kernel_4x16_avx2(a, in_dim, b_panel, kc, c, out_dim, nb, accumulate, bias_ptr),
            3 => kernel_3x16_avx2(a, in_dim, b_panel, kc, c, out_dim, nb, accumulate, bias_ptr),
            2 => kernel_2x16_avx2(a, in_dim, b_panel, kc, c, out_dim, nb, accumulate, bias_ptr),
            1 => kernel_1x16_avx2(a, in_dim, b_panel, kc, c, out_dim, nb, accumulate, bias_ptr),
            _ => unreachable!(),
        }
    }
}

/// Shared L2/L1 cache-blocked GEMM driver: iterates `NR_BLOCK=64` output-row blocks,
/// `KC=256` reduction blocks, and `16`-row micro-panels, delegating panel packing to `pack_panel`.
#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn run_blocked_gemm_avx2<F>(
    x_ptr: *const f32,
    t: usize,
    in_dim: usize,
    r_start: usize,
    r_end: usize,
    out_ptr: *mut f32,
    out_dim: usize,
    bias: Option<&[f32]>,
    mut pack_panel: F,
) where
    F: FnMut(usize, usize, usize, usize, *mut f32),
{
    let mut panel = AlignedPanelB([0.0f32; GEMM_KC * 16]);
    let mut r_blk = r_start;
    while r_blk < r_end {
        let blk_end = (r_blk + GEMM_NR_BLOCK).min(r_end);
        let mut k0 = 0;
        while k0 < in_dim {
            let kc = (in_dim - k0).min(GEMM_KC);
            let accumulate = k0 > 0;
            let last_k = k0 + kc == in_dim;

            let mut r = r_blk;
            while r < blk_end {
                let nb = (blk_end - r).min(16);
                pack_panel(r, nb, k0, kc, panel.0.as_mut_ptr());
                let bias_ptr = if last_k {
                    bias.map_or(std::ptr::null(), |b| b.as_ptr().add(r))
                } else {
                    std::ptr::null()
                };
                gemm_panel_avx2(
                    x_ptr,
                    t,
                    in_dim,
                    k0,
                    kc,
                    panel.0.as_ptr(),
                    out_ptr,
                    out_dim,
                    r,
                    nb,
                    accumulate,
                    bias_ptr,
                );
                r += 16;
            }
            k0 += kc;
        }
        r_blk = blk_end;
    }
}

/// Load 8 quantized elements (`Q8_64` when `IS_Q4 == false`, `Q4_64` when `IS_Q4 == true`)
/// and dequantize them into an `__m256` via `q * scale + qbias`.
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn dequant8_elem_avx2<const IS_Q4: bool>(
    src: *const u8,
    scale: std::arch::x86_64::__m256,
    qbias: std::arch::x86_64::__m256,
    mask_lo: std::arch::x86_64::__m128i,
) -> std::arch::x86_64::__m256 {
    use std::arch::x86_64::*;
    let q_u8 = if IS_Q4 {
        let raw = std::ptr::read_unaligned(src as *const u32);
        let v = _mm_cvtsi32_si128(raw as i32);
        let lo = _mm_and_si128(v, mask_lo);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask_lo);
        _mm_unpacklo_epi8(lo, hi)
    } else {
        _mm_loadl_epi64(src as *const __m128i)
    };
    let qf = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(q_u8));
    _mm256_fmadd_ps(qf, scale, qbias)
}

#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_q64_half8_avx2<const IS_Q4: bool>(
    packed: *const u8,
    scales: *const f32,
    qbiases: *const f32,
    row_bytes: usize,
    ng: usize,
    row0: usize,
    half_nb: usize,
    k0: usize,
    kc: usize,
    panel: *mut f32,
    col_off: usize,
) {
    use std::arch::x86_64::*;
    let g0 = k0 / 64;
    let ng_blk = kc / 64;
    let k0_bytes = if IS_Q4 { k0 / 2 } else { k0 };
    let group_bytes = if IS_Q4 { 32 } else { 64 };
    let chunk_bytes = if IS_Q4 { 4 } else { 8 };
    let mask_lo = _mm_set1_epi8(0x0F);

    if half_nb == 8 {
        let p: [*const u8; 8] = std::array::from_fn(|j| packed.add((row0 + j) * row_bytes + k0_bytes));
        let s: [*const f32; 8] = std::array::from_fn(|j| scales.add((row0 + j) * ng + g0));
        let b: [*const f32; 8] = std::array::from_fn(|j| qbiases.add((row0 + j) * ng + g0));

        for g_rel in 0..ng_blk {
            let sc: [f32; 8] = std::array::from_fn(|j| *s[j].add(g_rel));
            let qb: [f32; 8] = std::array::from_fn(|j| *b[j].add(g_rel));
            for c in 0..8 {
                let boff = g_rel * group_bytes + c * chunk_bytes;
                let koff = g_rel * 64 + c * 8;
                let r: [__m256; 8] = std::array::from_fn(|j| {
                    dequant8_elem_avx2::<IS_Q4>(
                        p[j].add(boff),
                        _mm256_broadcast_ss(&sc[j]),
                        _mm256_broadcast_ss(&qb[j]),
                        mask_lo,
                    )
                });
                transpose_8x8_ps_store(
                    r[0],
                    r[1],
                    r[2],
                    r[3],
                    r[4],
                    r[5],
                    r[6],
                    r[7],
                    panel.add(koff * 16 + col_off),
                );
            }
        }
    } else if half_nb > 0 {
        for g_rel in 0..ng_blk {
            for c in 0..8 {
                let boff = g_rel * group_bytes + c * chunk_bytes;
                let koff = g_rel * 64 + c * 8;
                let mut rv = [_mm256_setzero_ps(); 8];
                for (j, slot) in rv.iter_mut().enumerate().take(half_nb) {
                    *slot = dequant8_elem_avx2::<IS_Q4>(
                        packed.add((row0 + j) * row_bytes + k0_bytes + boff),
                        _mm256_set1_ps(*scales.add((row0 + j) * ng + g0 + g_rel)),
                        _mm256_set1_ps(*qbiases.add((row0 + j) * ng + g0 + g_rel)),
                        mask_lo,
                    );
                }
                transpose_8x8_ps_store(
                    rv[0],
                    rv[1],
                    rv[2],
                    rv[3],
                    rv[4],
                    rv[5],
                    rv[6],
                    rv[7],
                    panel.add(koff * 16 + col_off),
                );
            }
        }
    } else {
        let zero = _mm256_setzero_ps();
        for k in 0..kc {
            _mm256_store_ps(panel.add(k * 16 + col_off), zero);
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_f32_nt_half8_avx2(
    w: *const f32,
    in_dim: usize,
    row0: usize,
    half_nb: usize,
    k0: usize,
    kc: usize,
    alpha: f32,
    panel: *mut f32,
    col_off: usize,
) {
    use std::arch::x86_64::*;
    let scale_alpha = alpha != 1.0;
    let va = _mm256_set1_ps(alpha);
    let mut k_rel = 0;

    if half_nb == 8 {
        let p: [*const f32; 8] = std::array::from_fn(|j| w.add((row0 + j) * in_dim + k0));
        while k_rel + 8 <= kc {
            let r: [__m256; 8] = std::array::from_fn(|j| {
                let v = _mm256_loadu_ps(p[j].add(k_rel));
                if scale_alpha { _mm256_mul_ps(v, va) } else { v }
            });
            transpose_8x8_ps_store(
                r[0],
                r[1],
                r[2],
                r[3],
                r[4],
                r[5],
                r[6],
                r[7],
                panel.add(k_rel * 16 + col_off),
            );
            k_rel += 8;
        }
        while k_rel < kc {
            let dst = panel.add(k_rel * 16 + col_off);
            for (j, &pj) in p.iter().enumerate() {
                *dst.add(j) = *pj.add(k_rel) * alpha;
            }
            k_rel += 1;
        }
    } else if half_nb > 0 {
        while k_rel + 8 <= kc {
            let mut rv = [_mm256_setzero_ps(); 8];
            for (j, slot) in rv.iter_mut().enumerate().take(half_nb) {
                let v = _mm256_loadu_ps(w.add((row0 + j) * in_dim + k0 + k_rel));
                *slot = if scale_alpha { _mm256_mul_ps(v, va) } else { v };
            }
            transpose_8x8_ps_store(
                rv[0],
                rv[1],
                rv[2],
                rv[3],
                rv[4],
                rv[5],
                rv[6],
                rv[7],
                panel.add(k_rel * 16 + col_off),
            );
            k_rel += 8;
        }
        while k_rel < kc {
            let dst = panel.add(k_rel * 16 + col_off);
            for j in 0..half_nb {
                *dst.add(j) = *w.add((row0 + j) * in_dim + k0 + k_rel) * alpha;
            }
            for j in half_nb..8 {
                *dst.add(j) = 0.0;
            }
            k_rel += 1;
        }
    } else {
        let zero = _mm256_setzero_ps();
        for k in 0..kc {
            _mm256_store_ps(panel.add(k * 16 + col_off), zero);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_q64_panel16_avx2<const IS_Q4: bool>(
    packed: *const u8,
    scales: *const f32,
    qbiases: *const f32,
    row_bytes: usize,
    ng: usize,
    row0: usize,
    nb: usize,
    k0: usize,
    kc: usize,
    panel: *mut f32,
) {
    pack_q64_half8_avx2::<IS_Q4>(
        packed, scales, qbiases, row_bytes, ng, row0, nb.min(8), k0, kc, panel, 0,
    );
    pack_q64_half8_avx2::<IS_Q4>(
        packed,
        scales,
        qbiases,
        row_bytes,
        ng,
        row0 + 8,
        nb.saturating_sub(8),
        k0,
        kc,
        panel,
        8,
    );
}

#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_f32_nt_panel16_avx2(
    w: *const f32,
    in_dim: usize,
    row0: usize,
    nb: usize,
    k0: usize,
    kc: usize,
    alpha: f32,
    panel: *mut f32,
) {
    pack_f32_nt_half8_avx2(w, in_dim, row0, nb.min(8), k0, kc, alpha, panel, 0);
    pack_f32_nt_half8_avx2(
        w,
        in_dim,
        row0 + 8,
        nb.saturating_sub(8),
        k0,
        kc,
        alpha,
        panel,
        8,
    );
}

/// Cache-blocked 6x16 AVX2+FMA batched GEMM for `Q8_64` weights.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_q8_64_avx2_fma_range(
    x: &[f32],
    t: usize,
    in_dim: usize,
    ng: usize,
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
    bias: Option<&[f32]>,
    row_start: usize,
    r_start: usize,
    r_end: usize,
    out_ptr: *mut f32,
    out_dim: usize,
) {
    let (p_ptr, s_ptr, qb_ptr) = (packed.as_ptr(), scales.as_ptr(), qbiases.as_ptr());
    run_blocked_gemm_avx2(
        x.as_ptr(),
        t,
        in_dim,
        r_start,
        r_end,
        out_ptr,
        out_dim,
        bias,
        |r, nb, k0, kc, panel| {
            pack_q64_panel16_avx2::<false>(
                p_ptr,
                s_ptr,
                qb_ptr,
                in_dim,
                ng,
                row_start + r,
                nb,
                k0,
                kc,
                panel,
            );
        },
    );
}

/// Cache-blocked 6x16 AVX2+FMA batched GEMM for `Q4_64` weights.
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_q4_64_avx2_fma_range(
    x: &[f32],
    t: usize,
    in_dim: usize,
    ng: usize,
    packed: &[u8],
    scales: &[f32],
    qbiases: &[f32],
    bias: Option<&[f32]>,
    row_start: usize,
    r_start: usize,
    r_end: usize,
    out_ptr: *mut f32,
    out_dim: usize,
) {
    let (p_ptr, s_ptr, qb_ptr) = (packed.as_ptr(), scales.as_ptr(), qbiases.as_ptr());
    let row_bytes = in_dim / 2;
    run_blocked_gemm_avx2(
        x.as_ptr(),
        t,
        in_dim,
        r_start,
        r_end,
        out_ptr,
        out_dim,
        bias,
        |r, nb, k0, kc, panel| {
            pack_q64_panel16_avx2::<true>(
                p_ptr,
                s_ptr,
                qb_ptr,
                row_bytes,
                ng,
                row_start + r,
                nb,
                k0,
                kc,
                panel,
            );
        },
    );
}

/// Cache-blocked 6x16 AVX2+FMA batched GEMM for dense `F32` weights (`out = x @ W^T + bias`).
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn matmul_f32_avx2_fma_range(
    x: &[f32],
    t: usize,
    in_dim: usize,
    weight: &[f32],
    bias: Option<&[f32]>,
    row_start: usize,
    r_start: usize,
    r_end: usize,
    out_ptr: *mut f32,
    out_dim: usize,
) {
    let w_ptr = weight.as_ptr();
    run_blocked_gemm_avx2(
        x.as_ptr(),
        t,
        in_dim,
        r_start,
        r_end,
        out_ptr,
        out_dim,
        bias,
        |r, nb, k0, kc, panel| {
            pack_f32_nt_panel16_avx2(w_ptr, in_dim, row_start + r, nb, k0, kc, 1.0, panel);
        },
    );
}

/// Zero-allocation single-threaded `C[m, n] = alpha * A[m, k] @ B[n, k]^T` (used by prefill SDPA).
#[cfg(not(target_os = "macos"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sgemm_nt_avx2_fma(
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        c.fill(0.0);
        return;
    }
    let b_ptr = b.as_ptr();
    run_blocked_gemm_avx2(
        a.as_ptr(),
        m,
        k,
        0,
        n,
        c.as_mut_ptr(),
        n,
        None,
        |r, nb, k0, kc, panel| {
            pack_f32_nt_panel16_avx2(b_ptr, k, r, nb, k0, kc, alpha, panel);
        },
    );
}

#[cfg(not(target_os = "macos"))]
#[target_feature(enable = "avx2")]
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_f32_nn_panel16_avx2(
    b_ptr: *const f32,
    n: usize,
    r: usize,
    nb: usize,
    k0: usize,
    kc: usize,
    panel: *mut f32,
) {
    use std::arch::x86_64::*;
    if nb == 16 {
        for k_rel in 0..kc {
            let src = b_ptr.add((k0 + k_rel) * n + r);
            let dst = panel.add(k_rel * 16);
            _mm256_store_ps(dst, _mm256_loadu_ps(src));
            _mm256_store_ps(dst.add(8), _mm256_loadu_ps(src.add(8)));
        }
    } else {
        for k_rel in 0..kc {
            let src = b_ptr.add((k0 + k_rel) * n + r);
            let dst = panel.add(k_rel * 16);
            std::ptr::copy_nonoverlapping(src, dst, nb);
            for j in nb..16 {
                *dst.add(j) = 0.0;
            }
        }
    }
}

/// Zero-allocation single-threaded `C[m, n] = A[m, k] @ B[k, n]` (used by prefill SDPA).
#[cfg(not(target_os = "macos"))]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn sgemm_nn_avx2_fma(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 {
        c.fill(0.0);
        return;
    }
    let b_ptr = b.as_ptr();
    run_blocked_gemm_avx2(
        a.as_ptr(),
        m,
        k,
        0,
        n,
        c.as_mut_ptr(),
        n,
        None,
        |r, nb, k0, kc, panel| {
            pack_f32_nn_panel16_avx2(b_ptr, n, r, nb, k0, kc, panel);
        },
    );
}
