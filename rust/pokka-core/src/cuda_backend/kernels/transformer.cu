#include "common.cuh"

// Device-side step counter for zero-overhead CUDA Graph decode loops:
// step_state[0] = current KV cache slot (prefix + step)
// step_state[1] = current decode step index (0, 1, ...)
extern "C" __global__ void set_step_state(uint32_t *state, uint32_t slot, uint32_t step) {
    state[0] = slot;
    state[1] = step;
}

extern "C" __global__ void advance_step_state(uint32_t *state) {
    state[0] += 1u;
    state[1] += 1u;
}

// Build prefix [bos_before_voice, speaker_out[0..voice_count], embed[ids[0..n_ids]]] on GPU.
extern "C" __global__ void embed_gather(
    const half4 *__restrict__ bos,
    const half4 *__restrict__ voice,
    const half4 *__restrict__ table,
    const uint32_t *__restrict__ ids,
    half4 *__restrict__ out,
    uint32_t d4,
    uint32_t voice_count,
    uint32_t n_rows,
    uint32_t embed_rows_minus_1) {
    uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t row = blockIdx.y;
    if (col >= d4 || row >= n_rows) return;
    half4 v;
    if (row == 0u) {
        v = bos[col];
    } else if (row <= voice_count) {
        v = voice[(row - 1u) * d4 + col];
    } else {
        uint32_t tok = min(ids[row - 1u - voice_count], embed_rows_minus_1);
        v = table[(size_t)tok * d4 + col];
    }
    out[(size_t)row * d4 + col] = v;
}

// One block per token: d/4 threads (160 for Mini, 256 for Flagship).
extern "C" __global__ void rms(
    half4 *__restrict__ x,
    const half4 *__restrict__ delta,
    const float4 *__restrict__ post,
    const float4 *__restrict__ weight,
    half4 *__restrict__ out,
    uint32_t d,
    uint32_t has_res) {
    __shared__ float partial1[8], partial2[8];
    uint32_t tid = threadIdx.x;
    uint32_t d4 = d >> 2u;
    uint32_t base = blockIdx.x * d4;
    uint32_t lane = tid & 31u, warp = tid >> 5u, nwarps = d4 >> 5u;
    float4 u = half4_to_float4((has_res ? delta : x)[base + tid]);
    float ss = warp_sum(dot4(u, u));
    if (lane == 0u) partial1[warp] = ss;
    __syncthreads();
    float total = 0.0f;
    for (uint32_t i = 0u; i < nwarps; ++i) total += partial1[i];
    float inv = rsqrtf(total / (float)d + 1e-6f);
    if (has_res) {
        float4 res = add4(half4_to_float4(x[base + tid]), mul4(scale4(u, inv), __ldg(post + tid)));
        half4 a = float4_to_half4(res);
        x[base + tid] = a;
        u = half4_to_float4(a);
        ss = warp_sum(dot4(u, u));
        if (lane == 0u) partial2[warp] = ss;
        __syncthreads();
        total = 0.0f;
        for (uint32_t i = 0u; i < nwarps; ++i) total += partial2[i];
        inv = rsqrtf(total / (float)d + 1e-6f);
    }
    out[base + tid] = float4_to_half4(mul4(scale4(u, inv), __ldg(weight + tid)));
}

static __device__ __forceinline__ float2 normalized_pair(
    __half2 raw, const float2 *w, uint32_t lane, uint32_t pos, uint32_t rotary) {
    float2 a = __half22float2(raw);
    float inv = rsqrtf(warp_sum(dot2(a, a)) / 64.0f + 1e-6f);
    float2 wl = __ldg(w + lane);
    a.x *= inv * wl.x;
    a.y *= inv * wl.y;
    if (lane * 2u < rotary) {
        float angle = (float)pos * exp2f(-13.28771238f * (float)(lane * 2u) / (float)rotary);
        float s, c;
        sincosf(angle, &s, &c);
        a = make_float2(c * a.x - s * a.y, c * a.y + s * a.x);
    }
    return a;
}

extern "C" __global__ void kv_write(
    const __half2 *__restrict__ proj,
    const float2 *__restrict__ norm,
    const float *__restrict__ lam,
    __half2 *__restrict__ first,
    __half2 *__restrict__ keys,
    __half2 *__restrict__ vals,
    uint32_t d,
    uint32_t kv,
    uint32_t slot,
    uint32_t capacity,
    uint32_t rotary,
    uint32_t layer) {
    uint32_t lane = threadIdx.x;
    uint32_t t = slot + blockIdx.y;
    uint32_t i = blockIdx.x * 32u + lane;
    uint32_t src = blockIdx.y * (d + kv) + d + i;
    uint32_t dst = (blockIdx.x * capacity + t) * 32u + lane;
    float2 kn = normalized_pair(proj[src], norm, lane, t, rotary);
    keys[dst] = __floats2half2_rn(kn.x, kn.y);
    __half2 v = proj[src + (kv >> 1u)];
    uint32_t index = blockIdx.y * (kv >> 1u) + i;
    if (layer == 0u) {
        first[index] = v;
    } else {
        float2 vf = __half22float2(v);
        float2 v0 = __half22float2(first[index]);
        float l = __ldg(lam + blockIdx.x);
        v = __floats2half2_rn(fmaf(l, v0.x - vf.x, vf.x), fmaf(l, v0.y - vf.y, vf.y));
    }
    vals[dst] = v;
}

// Reduce 8 warp-local online-softmax accumulators and apply gated attention sigmoid.
static __device__ __forceinline__ void finish_gated_attn(
    float2 result,
    float peak,
    float sum,
    float2 *terms,
    float2 *stats,
    const __half2 *proj,
    uint32_t gate_idx,
    __half2 *out,
    uint32_t out_idx,
    uint32_t tid) {
    uint32_t lane = tid & 31u, part = tid >> 5u;
    terms[tid] = result;
    if (lane == 0u) stats[part] = make_float2(peak, sum);
    __syncthreads();
    if (part == 0u) {
        float top = warp_max(stats[lane & 7u].x);
        float2 value = make_float2(0.0f, 0.0f);
        float total = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            float w = fast_exp2f(stats[j].x - top);
            float2 tj = terms[j * 32u + lane];
            value.x = fmaf(tj.x, w, value.x);
            value.y = fmaf(tj.y, w, value.y);
            total = fmaf(stats[j].y, w, total);
        }
        float2 gate = __half22float2(proj[gate_idx]);
        out[out_idx] = __floats2half2_rn(
            __fdividef(value.x, total * (1.0f + __expf(-gate.x))),
            __fdividef(value.y, total * (1.0f + __expf(-gate.y))));
    }
}

// Fused kv_write + single-token decode attention (reads slot from step_state[0] for CUDA Graph replay).
extern "C" __global__ void attend_decode(
    const __half2 *__restrict__ proj,
    const float2 *__restrict__ q_norm,
    const float2 *__restrict__ k_norm,
    const float *__restrict__ lam,
    __half2 *__restrict__ first,
    __half2 *__restrict__ keys,
    __half2 *__restrict__ vals,
    __half2 *__restrict__ out,
    const uint32_t *__restrict__ step_state,
    uint32_t d,
    uint32_t kv,
    uint32_t capacity,
    uint32_t rotary,
    uint32_t layer,
    float scale) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u, part = tid >> 5u;
    uint32_t h = blockIdx.x;
    uint32_t gqa = d / kv;
    uint32_t kh = h / gqa;
    uint32_t slot = step_state[0];
    uint32_t q_src = h * 32u + lane;
    uint32_t base = kh * capacity * 32u + lane;

    float s_log2 = scale * 1.4426950408889634f;
    float2 q = normalized_pair(proj[q_src], q_norm, lane, slot, rotary);
    q.x *= s_log2;
    q.y *= s_log2;

    float peak = -1e30f, sum = 0.0f;
    float2 result = make_float2(0.0f, 0.0f);

    if (part == 0u) {
        uint32_t kv_i = kh * 32u + lane;
        uint32_t k_src = d + kv_i;
        float2 kn = normalized_pair(proj[k_src], k_norm, lane, slot, rotary);
        __half2 k_cur_h = __floats2half2_rn(kn.x, kn.y);
        __half2 v_raw = proj[k_src + (kv >> 1u)];
        __half2 v_cur_h;
        if (layer == 0u) {
            v_cur_h = v_raw;
        } else {
            float2 vf = __half22float2(v_raw);
            float2 v0 = __half22float2(first[kv_i]);
            float l = __ldg(lam + kh);
            v_cur_h = __floats2half2_rn(fmaf(l, v0.x - vf.x, vf.x), fmaf(l, v0.y - vf.y, vf.y));
        }
        if (h % gqa == 0u) {
            uint32_t dst = base + slot * 32u;
            keys[dst] = k_cur_h;
            vals[dst] = v_cur_h;
            if (layer == 0u) first[kv_i] = v_raw;
        }
        peak = warp_sum(dot2(q, __half22float2(k_cur_h)));
        sum = 1.0f;
        result = __half22float2(v_cur_h);
    }

    uint32_t i = part;
    for (; i + 8u < slot; i += 16u) {
        uint32_t idx0 = base + i * 32u;
        uint32_t idx1 = idx0 + 256u;
        float s0 = warp_sum(dot2(q, __half22float2(__ldg(keys + idx0))));
        float s1 = warp_sum(dot2(q, __half22float2(__ldg(keys + idx1))));
        float next = fmaxf(peak, fmaxf(s0, s1));
        float a = fast_exp2f(peak - next), b0 = fast_exp2f(s0 - next), b1 = fast_exp2f(s1 - next);
        float2 v0 = __half22float2(__ldg(vals + idx0));
        float2 v1 = __half22float2(__ldg(vals + idx1));
        result.x = fmaf(result.x, a, fmaf(b0, v0.x, b1 * v1.x));
        result.y = fmaf(result.y, a, fmaf(b0, v0.y, b1 * v1.y));
        sum = fmaf(sum, a, b0 + b1);
        peak = next;
    }
    if (i < slot) {
        uint32_t idx = base + i * 32u;
        float score = warp_sum(dot2(q, __half22float2(__ldg(keys + idx))));
        float next = fmaxf(peak, score);
        float a = fast_exp2f(peak - next), b = fast_exp2f(score - next);
        float2 v = __half22float2(__ldg(vals + idx));
        result.x = fmaf(result.x, a, b * v.x);
        result.y = fmaf(result.y, a, b * v.y);
        sum = fmaf(sum, a, b);
        peak = next;
    }

    __shared__ float2 terms[256];
    __shared__ float2 stats[8];
    finish_gated_attn(result, peak, sum, terms, stats, proj, q_src + (d >> 1u), out, h * 32u + lane, tid);
}

// Opt-in alignment-head attention capture over `[text_start .. text_start + text_len]`.
// 1 block (256 threads = 8 warps) per captured head; reads slot = step_state[0], step = step_state[1].
extern "C" __global__ void attend_align(
    const __half2 *__restrict__ proj,
    const float2 *__restrict__ q_norm,
    const __half2 *__restrict__ keys,
    float *__restrict__ out,
    const uint32_t *__restrict__ step_state,
    uint32_t d,
    uint32_t kv,
    uint32_t capacity,
    uint32_t rotary,
    uint32_t head,
    uint32_t text_start,
    uint32_t text_len,
    uint32_t accum,
    float scale,
    float inv_heads) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u, part = tid >> 5u;
    uint32_t slot = step_state[0];
    uint32_t step = step_state[1];
    uint32_t gqa = d / kv;
    uint32_t kh = head / gqa;
    uint32_t q_src = head * 32u + lane;
    uint32_t base = kh * capacity * 32u + lane;

    float2 q = normalized_pair(proj[q_src], q_norm, lane, slot, rotary);
    q.x *= scale;
    q.y *= scale;

    float peak = -1e30f;
    for (uint32_t k = part; k < text_len; k += 8u) {
        float s = warp_sum(dot2(q, __half22float2(__ldg(keys + base + (text_start + k) * 32u))));
        peak = fmaxf(peak, s);
    }
    __shared__ float scratch[8];
    if (lane == 0u) scratch[part] = peak;
    __syncthreads();
    if (part == 0u) {
        float m = warp_max(scratch[lane & 7u]);
        if (lane == 0u) scratch[0] = m;
    }
    __syncthreads();
    float top = scratch[0];

    float sum = 0.0f;
    for (uint32_t k = part; k < text_len; k += 8u) {
        float s = warp_sum(dot2(q, __half22float2(__ldg(keys + base + (text_start + k) * 32u))));
        sum += __expf(s - top);
    }
    if (lane == 0u) scratch[part] = sum;
    __syncthreads();
    if (part == 0u) {
        float tot = warp_sum(lane < 8u ? scratch[lane] : 0.0f);
        if (lane == 0u) scratch[0] = tot;
    }
    __syncthreads();
    float inv_sum = (scratch[0] > 1e-12f) ? (inv_heads / scratch[0]) : 0.0f;

    uint32_t out_base = step * text_len;
    for (uint32_t k = part; k < text_len; k += 8u) {
        float s = warp_sum(dot2(q, __half22float2(__ldg(keys + base + (text_start + k) * 32u))));
        if (lane == 0u) {
            float w = __expf(s - top) * inv_sum;
            if (accum == 0u) {
                out[out_base + k] = w;
            } else {
                out[out_base + k] += w;
            }
        }
    }
}

// Small-row fallback attention (used if prefill rows < 4).
extern "C" __global__ void attend(
    const __half2 *__restrict__ proj,
    const float2 *__restrict__ norm,
    const __half2 *__restrict__ keys,
    const __half2 *__restrict__ vals,
    __half2 *__restrict__ out,
    uint32_t d,
    uint32_t kv,
    uint32_t slot,
    uint32_t prefix,
    uint32_t capacity,
    uint32_t rotary,
    float scale) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u, part = tid >> 5u;
    uint32_t h = blockIdx.x;
    uint32_t src = blockIdx.y * (d + kv) + h * 32u + lane;
    uint32_t base = (h / (d / kv)) * capacity * 32u + lane;
    float s_log2 = scale * 1.4426950408889634f;
    float2 q = normalized_pair(proj[src], norm, lane, slot + blockIdx.y, rotary);
    q.x *= s_log2; q.y *= s_log2;
    uint32_t end = max(prefix, slot + blockIdx.y + 1u);

    float peak = -1e30f, sum = 0.0f;
    float2 result = make_float2(0.0f, 0.0f);
    for (uint32_t i = part; i < end; i += 8u) {
        uint32_t idx = base + i * 32u;
        float score = warp_sum(dot2(q, __half22float2(__ldg(keys + idx))));
        float next = fmaxf(peak, score);
        float a = fast_exp2f(peak - next), b = fast_exp2f(score - next);
        float2 v = __half22float2(__ldg(vals + idx));
        result.x = fmaf(result.x, a, b * v.x);
        result.y = fmaf(result.y, a, b * v.y);
        sum = fmaf(sum, a, b);
        peak = next;
    }

    __shared__ float2 terms[256];
    __shared__ float2 stats[8];
    finish_gated_attn(
        result, peak, sum, terms, stats, proj, src + (d >> 1u), out, blockIdx.y * (d >> 1u) + h * 32u + lane, tid);
}

// Prefill bidirectional attention: tiles 4 Q rows per block across 8 warps (256 threads).
extern "C" __global__ void attend_prefill(
    const __half2 *__restrict__ proj,
    const float2 *__restrict__ norm,
    const __half2 *__restrict__ keys,
    const __half2 *__restrict__ vals,
    __half2 *__restrict__ out,
    uint32_t d,
    uint32_t kv,
    uint32_t slot,
    uint32_t rows,
    uint32_t capacity,
    uint32_t rotary,
    float scale) {
    uint32_t tid = threadIdx.x;
    uint32_t lane = tid & 31u, part = tid >> 5u;
    uint32_t h = blockIdx.x;
    uint32_t row0 = blockIdx.y * 4u;
    uint32_t stride = d + kv;
    uint32_t base = (h / (d / kv)) * capacity * 32u + lane;
    float s_log2 = scale * 1.4426950408889634f;

    float2 q[4];
    float peak[4], sum[4];
    float2 result[4];
#pragma unroll
    for (uint32_t q_i = 0u; q_i < 4u; ++q_i) {
        uint32_t r = min(row0 + q_i, rows - 1u);
        uint32_t src = r * stride + h * 32u + lane;
        float2 qv = normalized_pair(proj[src], norm, lane, slot + r, rotary);
        q[q_i] = make_float2(qv.x * s_log2, qv.y * s_log2);
        peak[q_i] = -1e30f;
        sum[q_i] = 0.0f;
        result[q_i] = make_float2(0.0f, 0.0f);
    }

    uint32_t i = part;
    for (; i + 8u < rows; i += 16u) {
        uint32_t idx0 = base + i * 32u;
        uint32_t idx1 = idx0 + 256u;
        float2 k0 = __half22float2(__ldg(keys + idx0));
        float2 k1 = __half22float2(__ldg(keys + idx1));
        float2 v0 = __half22float2(__ldg(vals + idx0));
        float2 v1 = __half22float2(__ldg(vals + idx1));
#pragma unroll
        for (uint32_t q_i = 0u; q_i < 4u; ++q_i) {
            float s0 = warp_sum(dot2(q[q_i], k0));
            float s1 = warp_sum(dot2(q[q_i], k1));
            float next = fmaxf(peak[q_i], fmaxf(s0, s1));
            float a = fast_exp2f(peak[q_i] - next), b0 = fast_exp2f(s0 - next), b1 = fast_exp2f(s1 - next);
            result[q_i].x = fmaf(result[q_i].x, a, fmaf(b0, v0.x, b1 * v1.x));
            result[q_i].y = fmaf(result[q_i].y, a, fmaf(b0, v0.y, b1 * v1.y));
            sum[q_i] = fmaf(sum[q_i], a, b0 + b1);
            peak[q_i] = next;
        }
    }
    if (i < rows) {
        uint32_t idx = base + i * 32u;
        float2 k = __half22float2(__ldg(keys + idx));
        float2 v = __half22float2(__ldg(vals + idx));
#pragma unroll
        for (uint32_t q_i = 0u; q_i < 4u; ++q_i) {
            float score = warp_sum(dot2(q[q_i], k));
            float next = fmaxf(peak[q_i], score);
            float a = fast_exp2f(peak[q_i] - next), b = fast_exp2f(score - next);
            result[q_i].x = fmaf(result[q_i].x, a, b * v.x);
            result[q_i].y = fmaf(result[q_i].y, a, b * v.y);
            sum[q_i] = fmaf(sum[q_i], a, b);
            peak[q_i] = next;
        }
    }

    __shared__ float2 terms[256];
    __shared__ float2 stats[8];
#pragma unroll
    for (uint32_t q_i = 0u; q_i < 4u; ++q_i) {
        uint32_t r = row0 + q_i;
        if (r >= rows) break;
        uint32_t src = r * stride + h * 32u + lane;
        finish_gated_attn(
            result[q_i], peak[q_i], sum[q_i], terms, stats, proj, src + (d >> 1u),
            out, r * (d >> 1u) + h * 32u + lane, tid);
        __syncthreads();
    }
}

extern "C" __global__ void swiglu(
    const half4 *__restrict__ src,
    half4 *__restrict__ dst,
    uint32_t width) {
    uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t y = blockIdx.y;
    if (x >= width) return;
    uint32_t base = y * 2u * width + x;
    float4 v = half4_to_float4(src[base]);
    float4 u = half4_to_float4(src[base + width]);
    dst[y * width + x] = float4_to_half4(make_float4(
        silu_f32(v.x) * u.x,
        silu_f32(v.y) * u.y,
        silu_f32(v.z) * u.z,
        silu_f32(v.w) * u.w));
}
