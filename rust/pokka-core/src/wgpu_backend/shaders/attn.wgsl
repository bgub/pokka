struct AttnParams {
    d_model: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    capacity: u32,
    flags: u32, // bit0=gated, bit1=has_qk_norm, bit2=has_v_res, bit3=return_v0
    scale: f32,
}

@group(0) @binding(0) var<uniform> ap: AttnParams;
@group(0) @binding(1) var<storage, read> proj_buf: array<f32>;
@group(0) @binding(2) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(3) var<storage, read> k_norm_w: array<f32>;
@group(0) @binding(4) var<storage, read> v_res_lam: array<f32>;
@group(0) @binding(5) var<storage, read_write> v0_buf: array<f32>;
@group(0) @binding(6) var<storage, read_write> k_cache: array<f32>;
@group(0) @binding(7) var<storage, read_write> v_cache: array<f32>;
@group(0) @binding(8) var<storage, read_write> attn_out: array<f32>;

// xy = causal position and prefix length (zero during decoding)
@group(0) @binding(9) var<uniform> pos: vec2u;
var<workgroup> scores: array<f32, 2048>;
var<workgroup> parts: array<vec2f, 256>;
var<workgroup> asmem: array<f32, 64>;
var<workgroup> kv_tmp: array<f32, 64>;

@compute @workgroup_size(64)
fn kv_update(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let kh = wg.x;
    if (kh >= ap.num_kv_heads) { return; }
    let d = lid.x; // assumes head_dim == 64
    let kv_dim = ap.num_kv_heads * ap.head_dim;
    let gated = (ap.flags & 1u) != 0u;
    let has_qk = (ap.flags & 2u) != 0u;
    let has_vres = (ap.flags & 4u) != 0u;
    let ret_v0 = (ap.flags & 8u) != 0u;
    let width = select(ap.d_model, 2u * ap.d_model, gated);
    let kv_off = width + wg.y * (width + 2u * kv_dim);

    // 1. K: load, RMSNorm, partial RoPE, store into k_cache[kh, slot, d]
    let k_raw = proj_buf[kv_off + kh * 64u + d];
    var k_val = k_raw;
    if (has_qk) {
        asmem[d] = k_raw * k_raw;
        workgroupBarrier();
        if (d < 32u) { asmem[d] = asmem[d] + asmem[d + 32u]; }
        workgroupBarrier();
        if (d < 16u) { asmem[d] = asmem[d] + asmem[d + 16u]; }
        workgroupBarrier();
        if (d < 8u) { asmem[d] = asmem[d] + asmem[d + 8u]; }
        workgroupBarrier();
        if (d < 4u) { asmem[d] = asmem[d] + asmem[d + 4u]; }
        workgroupBarrier();
        if (d < 2u) { asmem[d] = asmem[d] + asmem[d + 2u]; }
        workgroupBarrier();
        let inv = inverseSqrt((asmem[0] + asmem[1]) / 64.0 + 1e-6);
        k_val = k_raw * inv * k_norm_w[d];
    }
    kv_tmp[d] = k_val;
    workgroupBarrier();
    var k_rot = k_val;
    if (d < ap.rope_dims) {
        let pair = d >> 1u;
        let is_odd = (d & 1u) == 1u;
        let freq = 1.0 / pow(10000.0, f32(2u * pair) / f32(ap.rope_dims));
        let ang = f32((pos.x + wg.y)) * freq;
        let c = cos(ang);
        let s = sin(ang);
        let x0 = kv_tmp[2u * pair];
        let x1 = kv_tmp[2u * pair + 1u];
        k_rot = select(x0 * c - x1 * s, x0 * s + x1 * c, is_odd);
    }
    let cache_idx = (kh * ap.capacity + (pos.x + wg.y)) * 64u + d;
    k_cache[(kh*64u + d)*ap.capacity + pos.x + wg.y] = k_rot;

    // 2. V: raw v0 capture + optional value residual + store into v_cache[kh, slot, d]
    let v_raw = proj_buf[kv_off + kv_dim + kh * 64u + d];
    if (ret_v0) {
        v0_buf[wg.y * kv_dim + kh * 64u + d] = v_raw;
    }
    var v_val = v_raw;
    if (has_vres) {
        let lam = v_res_lam[kh];
        v_val = (1.0 - lam) * v_raw + lam * v0_buf[wg.y * kv_dim + kh * 64u + d];
    }
    v_cache[cache_idx] = v_val;
}

@compute @workgroup_size(256)
fn sdpa_step(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let h = wg.x;
    if (h >= ap.num_heads) { return; }
    let lane = lid.x;
    let d = lane%64u; // 0..64 (head_dim == 64)
    let heads_per_kv = ap.num_heads / ap.num_kv_heads;
    let kh = h / heads_per_kv;
    let gated = (ap.flags & 1u) != 0u;
    let has_qk = (ap.flags & 2u) != 0u;

    // 1. Q: load, RMSNorm, partial RoPE
    let offset = wg.y * (select(ap.d_model, 2u * ap.d_model, gated) + 128u * ap.num_kv_heads);
    let q_raw = proj_buf[offset + h * 64u + d];
    var q_val = q_raw;
    if (has_qk) {
        if (lane<64u) {asmem[d] = q_raw * q_raw;}
        workgroupBarrier();
        if (lane < 32u) { asmem[d] = asmem[d] + asmem[d + 32u]; }
        workgroupBarrier();
        if (lane < 16u) { asmem[d] = asmem[d] + asmem[d + 16u]; }
        workgroupBarrier();
        if (lane < 8u) { asmem[d] = asmem[d] + asmem[d + 8u]; }
        workgroupBarrier();
        if (lane < 4u) { asmem[d] = asmem[d] + asmem[d + 4u]; }
        workgroupBarrier();
        if (lane < 2u) { asmem[d] = asmem[d] + asmem[d + 2u]; }
        workgroupBarrier();
        let inv = inverseSqrt((asmem[0] + asmem[1]) / 64.0 + 1e-6);
        q_val = q_raw * inv * q_norm_w[d];
    }
    if (lane<64u) {kv_tmp[d] = q_val;}
    workgroupBarrier();
    var q_rot = q_val;
    if (d < ap.rope_dims) {
        let pair = d >> 1u;
        let is_odd = (d & 1u) == 1u;
        let freq = 1.0 / pow(10000.0, f32(2u * pair) / f32(ap.rope_dims));
        let ang = f32((pos.x + wg.y)) * freq;
        let c = cos(ang);
        let s = sin(ang);
        let x0 = kv_tmp[2u * pair];
        let x1 = kv_tmp[2u * pair + 1u];
        q_rot = select(x0 * c - x1 * s, x0 * s + x1 * c, is_odd);
    }

    // One lane per key, then one lane per output channel. Tiling keeps
    // workgroup storage bounded even for a large KV cache.
    let len = max(pos.y, pos.x + wg.y + 1u);
    let base = kh * ap.capacity * 64u;
    workgroupBarrier();
    if (lane<64u) {kv_tmp[d] = q_rot * ap.scale;}
    workgroupBarrier();
    var sum = 0.0;
    var value = 0.0;
    var peak = -1e30;
    for (var first = 0u; first < len; first += 2048u) {
        let end = min(first + 2048u, len);
        var local_max = peak;
        for (var t = first+lane; t < end; t += 256u) {
            var dotp = 0.;
            for (var c = 0u; c < 64u; c++) {
                dotp = fma(kv_tmp[c], k_cache[base+c*ap.capacity+t], dotp);
            }
            scores[t-first] = dotp;
            local_max = max(local_max,dotp);
        }
        parts[lane] = vec2f(local_max,0.);
        workgroupBarrier();
        for (var stride = 128u; stride > 0u; stride /= 2u) {
            if (lane < stride) { parts[lane] = max(parts[lane],parts[lane+stride]); }
            workgroupBarrier();
        }
        let next_peak = parts[0].x;
        let scale = exp(peak-next_peak);
        value *= scale;
        sum *= scale;
        peak = next_peak;
        for (var t = first+lane; t < end; t += 256u) {
            scores[t-first] = exp(scores[t-first]-peak);
        }
        workgroupBarrier();
        for (var t = first + lane/64u; t < end; t+=4u) {
            let w = scores[t-first];
            value = fma(w,v_cache[base+t*64u+d],value);
            sum += w;
        }
        workgroupBarrier();
    }
    parts[lane] = vec2f(value,sum);
    workgroupBarrier();
    if (lane>=64u) {return;}
    let result = parts[d] + parts[d+64u] + parts[d+128u] + parts[d+192u];
    var out_v = result.x / result.y;
    if (gated) {
        let g = proj_buf[offset + ap.d_model + h * 64u + d];
        out_v = out_v * (1.0 / (1.0 + exp(-g)));
    }
    attn_out[wg.y * ap.d_model + h * 64u + d] = out_v;
}
