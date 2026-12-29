//! Shared validation, quantization-packing, and streaming-control helpers for the
//! GPU backends (Metal, CUDA, and WebGPU).

use crate::model::SimpleRng;
#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
use crate::{GenParams, PokkaModel};
#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
use half::f16;
#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
use std::ops::Range;

#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
pub(crate) fn validate_model(
    model: &PokkaModel,
    capacity: usize,
    backend: &str,
) -> Result<(), String> {
    let a = &model.config.arch;
    let d = a.d_model;
    let cond = a.cond_dim();
    let rotary = a.rope_dims();
    let z_ok = match &model.z_proj {
        Some(l) => l.in_dim == d && l.out_dim == cond,
        None => cond == d,
    };
    if !(32..=4096).contains(&capacity)
        || !matches!(d, 640 | 1024)
        || a.num_heads != d / 64
        || a.dim_feedforward != 3 * d
        || !a.prefix_lm
        || !a.four_norm
        || a.ldim() != 32
        || a.num_kv_heads == 0
        || !a.num_heads.is_multiple_of(a.num_kv_heads)
        || cond == 0
        || !cond.is_multiple_of(64)
        || rotary > 64
        || !rotary.is_multiple_of(2)
        || a.flow_dim != 768
        || model.transformer.layers.is_empty()
        || model.emb_std.len() != 32
        || model.emb_mean.len() != 32
        || model.bos_emb.len() != 32
        || model.flow_net.t_const.len() != 768
        || model.out_norm.len() != d
        || model.bos_before_voice.len() != d
        || model.embed_rows == 0
        || model.embed_weight.len() != model.embed_rows * d
        || (model.input_linear.in_dim, model.input_linear.out_dim) != (32, d)
        || (model.speaker_proj.in_dim, model.speaker_proj.out_dim) != (32, d)
        || !z_ok
    {
        return Err(format!("unsupported {backend} model or cache size"));
    }
    Ok(())
}

#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
pub(crate) fn validate_transformer_layers(m: &PokkaModel, backend: &str) -> Result<(), String> {
    let arch = &m.config.arch;
    let d = arch.d_model;
    let kv = arch.num_kv_heads * 64;
    let ff = arch.dim_feedforward;
    for l in &m.transformer.layers {
        let a = &l.self_attn;
        if !a.gated_attn
            || l.norm1.len() != d
            || l.norm2.len() != d
            || l.norm1_post.as_ref().is_none_or(|v| v.len() != d)
            || l.norm2_post.as_ref().is_none_or(|v| v.len() != d)
            || a.q_norm.as_ref().is_none_or(|v| v.len() != 64)
            || a.k_norm.as_ref().is_none_or(|v| v.len() != 64)
            || a.v_res_lam.as_ref().is_some_and(|v| v.len() != kv / 64)
            || a.in_proj.in_dim != d
            || a.in_proj.out_dim != 2 * (d + kv)
            || (a.out_proj.in_dim, a.out_proj.out_dim) != (d, d)
            || (l.linear1.in_dim, l.linear1.out_dim) != (d, 2 * ff)
            || (l.linear2.in_dim, l.linear2.out_dim) != (ff, d)
        {
            return Err(format!("unsupported {backend} transformer layout"));
        }
    }
    Ok(())
}

#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
pub(crate) fn validate_vocos_layout(m: &PokkaModel, backend: &str) -> Result<(), String> {
    let v = &m.vocos;
    let c = &v.cfg;
    if (
        c.dim,
        c.in_dim,
        c.upsample_factor,
        c.n_fft,
        c.hop_length,
        c.pre_right_pad,
        c.istft_lookahead_hops,
    ) != (640, 32, 8, 960, 240, 1, 2)
        || (c.log_mag_min, c.log_mag_max) != (-12., 6.)
        || c.lookahead_frames != 2
        || v.blocks.iter().map(|b| b.dwconv.right_pad).sum::<usize>() != 6
        || v.pre_conv.weight.len() != 640 * 96
        || v.pre_conv.bias.len() != 640
    {
        return Err(format!("unsupported {backend} vocoder layout"));
    }
    Ok(())
}

pub(crate) fn vocos_twiddle_960() -> Vec<f32> {
    (0..960)
        .flat_map(|i| {
            let (s, c) = (std::f64::consts::TAU * i as f64 / 960.).sin_cos();
            [c as f32, s as f32]
        })
        .collect()
}

/// Quantize a dense `[n, k]` F32 weight matrix into Q8_16 codes plus interleaved
/// `(scale, bias)` IEEE-754 `f16` bit pairs (no intermediate `Vec<f32>`).
#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
pub(crate) fn quantize_f32_to_q8_16(weight: &[f32], k: usize, n: usize) -> (Vec<u8>, Vec<u16>) {
    const GS: usize = 16;
    let ng = k / GS;
    let mut packed = vec![0u8; n * k];
    let mut affine_f16 = Vec::with_capacity(n * ng * 2);
    for r in 0..n {
        let row = &weight[r * k..(r + 1) * k];
        for grp_i in 0..ng {
            let grp = &row[grp_i * GS..(grp_i + 1) * GS];
            let mut vmin = f32::INFINITY;
            let mut vmax = f32::NEG_INFINITY;
            for &v in grp {
                vmin = vmin.min(v);
                vmax = vmax.max(v);
            }
            let scale = if vmax - vmin > 1e-12 {
                (vmax - vmin) / 255.0
            } else {
                1.0
            };
            let inv = 1.0 / scale;
            affine_f16.push(f16::from_f32(scale).to_bits());
            affine_f16.push(f16::from_f32(vmin).to_bits());
            let dst = &mut packed[r * k + grp_i * GS..r * k + (grp_i + 1) * GS];
            for j in 0..GS {
                dst[j] = ((grp[j] - vmin) * inv).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    (packed, affine_f16)
}

/// Interleave per-group `(scale, qbias)` directly into IEEE-754 `f16` bit pairs.
#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
pub(crate) fn pack_affine_f16_pairs(scales: &[f32], qbiases: &[f32]) -> Vec<u16> {
    let mut out = Vec::with_capacity(scales.len() * 2);
    for (&s, &b) in scales.iter().zip(qbiases) {
        out.push(f16::from_f32(s).to_bits());
        out.push(f16::from_f32(b).to_bits());
    }
    out
}

#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
pub(crate) fn f32_to_f16_bits(src: &[f32], dst: &mut [u16]) {
    for (o, &v) in dst.iter_mut().zip(src) {
        *o = f16::from_f32(v).to_bits();
    }
}

/// Fill `count` rows of width `ldim` into `dst[..count * ldim]` starting at decode step `start_step`.
pub(crate) fn fill_noise_batch(
    dst: &mut [f32],
    start_step: usize,
    count: usize,
    ldim: usize,
    rng: &mut SimpleRng,
    std_dev: f32,
    noise_override: Option<&[f32]>,
) {
    for (i, row) in dst[..count * ldim].chunks_exact_mut(ldim).enumerate() {
        let off = (start_step + i) * ldim;
        if let Some(src) = noise_override.and_then(|x| x.get(off..off + ldim)) {
            row.copy_from_slice(src);
        } else {
            rng.fill_normal(row, std_dev);
        }
    }
}

#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
pub(crate) fn fill_noise_range(
    dst: &mut [f32],
    range: Range<usize>,
    rng: &mut SimpleRng,
    std_dev: f32,
    noise_override: Option<&[f32]>,
) {
    let start = range.start;
    let count = range.len();
    fill_noise_batch(
        &mut dst[start * 32..(start + count) * 32],
        start,
        count,
        32,
        rng,
        std_dev,
        noise_override,
    );
}

#[cfg(any(
    all(feature = "wgpu-gpu", target_os = "macos", target_arch = "aarch64"),
    all(
        any(target_os = "linux", target_os = "windows"),
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
pub(crate) fn update_eos_limit(
    scores: &[f32],
    batch_start: usize,
    params: &GenParams,
    limit: &mut usize,
) {
    for (i, &score) in scores.iter().enumerate() {
        let step = batch_start + i;
        if step >= params.min_steps_before_eos && score > params.eos_threshold {
            *limit = (*limit).min(step.saturating_add(params.steps_after_eos.max(1)));
            break;
        }
    }
}
