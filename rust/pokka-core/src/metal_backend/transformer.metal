// Build prefix [bos_before_voice, speaker_out[0..count], embed[ids[0..n_ids]]] directly on GPU.
// Eliminates CPU f32->f16 conversion loop over 100k-300k embedding elements and blit encoder!
kernel void embed_gather(device const half4 *bos [[buffer(0)]],
                         device const half4 *voice [[buffer(1)]],
                         device const half4 *table [[buffer(2)]],
                         device const uint *ids [[buffer(3)]],
                         device half4 *out [[buffer(4)]],
                         constant uint4 &p [[buffer(10)]], // (d4, voice_count, n_rows, embed_rows_minus_1)
                         uint2 id [[thread_position_in_grid]]) {
    uint col = id.x, row = id.y;
    uint d4 = p.x;
    if (col >= d4 || row >= p.z)
        return;
    half4 v;
    if (row == 0) {
        v = bos[col];
    } else if (row <= p.y) {
        v = voice[(row - 1) * d4 + col];
    } else {
        uint tok = min(ids[row - 1 - p.y], p.w);
        v = table[tok * d4 + col];
    }
    out[row * d4 + col] = v;
}

// One threadgroup per token: d/4 threads (160 for Mini, 256 for Flagship),
// each thread owns one float4 with zero loop. Fold post-norm, residual add,
// and the next input normalization into one dispatch.
kernel void rms(device half4 *x [[buffer(0)]], device const half4 *delta [[buffer(1)]],
                device const float4 *post [[buffer(2)]], device const float4 *weight [[buffer(3)]],
                device half4 *out [[buffer(4)]], constant uint2 &p [[buffer(10)]],
                uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float partial1[8], partial2[8];
    uint d = p.x, d4 = d / 4, base = row * d4;
    uint lane = tid % 32, sg = tid / 32, nsg = d4 / 32;
    float4 u = float4((p.y ? delta : x)[base + tid]);
    float ss = simd_sum(dot(u, u));
    if (lane == 0)
        partial1[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0;
    for (uint i = 0; i < nsg; ++i)
        total += partial1[i];
    float inv = rsqrt(total / float(d) + 1e-6f);
    if (p.y) {
        half4 a = x[base + tid] + half4(u * inv * post[tid]);
        x[base + tid] = a;
        u = float4(a);
        ss = simd_sum(dot(u, u));
        if (lane == 0)
            partial2[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        total = 0;
        for (uint i = 0; i < nsg; ++i)
            total += partial2[i];
        inv = rsqrt(total / float(d) + 1e-6f);
    }
    out[base + tid] = half4(u * inv * weight[tid]);
}

struct Attention {
    uint d, kv, slot, prefix, capacity, rotary, layer;
    float scale;
};
inline float2 normalized_pair(half2 raw, device const float2 *w, uint lane, uint pos, uint rotary) {
    float2 a = float2(raw);
    a *= rsqrt(simd_sum(dot(a, a)) / 64.f + 1.e-6f) * w[lane];
    if (lane * 2 < rotary) {
        float angle = float(pos) * exp2(-13.28771238f * float(lane * 2) / float(rotary));
        float c = cos(angle), s = sin(angle);
        a = float2(c * a.x - s * a.y, c * a.y + s * a.x);
    }
    return a;
}
// The first layer captures V for value residuals. Keys and values remain
// resident in half precision from prefill through the last audio frame.
kernel void kv_write(device const half2 *proj [[buffer(0)]], device const float2 *norm [[buffer(1)]],
                     device const float *lam [[buffer(2)]], device half2 *first [[buffer(3)]],
                     device half2 *keys [[buffer(4)]], device half2 *vals [[buffer(5)]],
                     constant Attention &p [[buffer(10)]], uint2 g [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_threadgroup]]) {
    uint t = p.slot + g.y, i = g.x * 32 + lane;
    uint src = g.y * (p.d + p.kv) + p.d + i;
    uint dst = (g.x * p.capacity + t) * 32 + lane;
    keys[dst] = half2(normalized_pair(proj[src], norm, lane, t, p.rotary));
    half2 v = proj[src + p.kv / 2];
    uint index = g.y * (p.kv / 2) + i;
    if (p.layer == 0)
        first[index] = v;
    else
        v = half2(mix(float2(v), float2(first[index]), lam[g.x]));
    vals[dst] = v;
}

// Fused kv_write + single-token decode attention (rows == 1, p.prefix == 0).
// Eliminates all 28/12 kv_write dispatches and serial barriers per decode step!
// Part 0 computes K/V for p.slot in registers, scores it directly, and the first Q head
// of each KV group persists K/V (and layer 0's v0) to the cache while all 8 parts scan 0..p.slot.
kernel void attend_decode(device const half2 *proj [[buffer(0)]], device const float2 *q_norm [[buffer(1)]],
                          device const float2 *k_norm [[buffer(2)]], device const float *lam [[buffer(3)]],
                          device half2 *first [[buffer(4)]], device half2 *keys [[buffer(5)]],
                          device half2 *vals [[buffer(6)]], device half2 *out [[buffer(7)]],
                          constant Attention &p [[buffer(10)]],
                          uint h [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint lane = tid % 32, part = tid / 32;
    uint gqa = p.d / p.kv;
    uint kh = h / gqa;
    uint q_src = h * 32 + lane;
    uint base = kh * p.capacity * 32 + lane;
    float2 q = normalized_pair(proj[q_src], q_norm, lane, p.slot, p.rotary) * (p.scale * 1.4426950408889634f);
    float peak = -1e30f, sum = 0;
    float2 result = 0;
    if (part == 0) {
        uint kv_i = kh * 32 + lane;
        uint k_src = p.d + kv_i;
        half2 k_cur_h = half2(normalized_pair(proj[k_src], k_norm, lane, p.slot, p.rotary));
        half2 v_raw = proj[k_src + p.kv / 2];
        half2 v_cur_h = p.layer == 0 ? v_raw : half2(mix(float2(v_raw), float2(first[kv_i]), lam[kh]));
        if (h % gqa == 0) {
            uint dst = base + p.slot * 32;
            keys[dst] = k_cur_h;
            vals[dst] = v_cur_h;
            if (p.layer == 0)
                first[kv_i] = v_raw;
        }
        peak = simd_sum(dot(q, float2(k_cur_h)));
        sum = 1.f;
        result = float2(v_cur_h);
    }
    uint i = part;
    for (; i + 8 < p.slot; i += 16) {
        uint idx0 = base + i * 32;
        uint idx1 = idx0 + 256;
        float s0 = simd_sum(dot(q, float2(keys[idx0])));
        float s1 = simd_sum(dot(q, float2(keys[idx1])));
        float next = max(peak, max(s0, s1));
        float a = exp2(peak - next), b0 = exp2(s0 - next), b1 = exp2(s1 - next);
        result = result * a + b0 * float2(vals[idx0]) + b1 * float2(vals[idx1]);
        sum = sum * a + b0 + b1;
        peak = next;
    }
    if (i < p.slot) {
        uint idx = base + i * 32;
        float score = simd_sum(dot(q, float2(keys[idx])));
        float next = max(peak, score), a = exp2(peak - next), b = exp2(score - next);
        result = result * a + b * float2(vals[idx]);
        sum = sum * a + b;
        peak = next;
    }
    threadgroup float2 terms[256], stats[8];
    terms[tid] = result;
    if (lane == 0)
        stats[part] = float2(peak, sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
        float top = simd_max(stats[lane % 8].x);
        float2 value = 0;
        float total = 0;
        for (uint i = 0; i < 8; i++) {
            float w = exp2(stats[i].x - top);
            value += terms[i * 32 + lane] * w;
            total += stats[i].y * w;
        }
        float2 gate = float2(proj[q_src + p.d / 2]);
        out[h * 32 + lane] = half2(value / (total * (1.f + exp(-gate))));
    }
}

struct AlignParams {
    uint d_kv;
    uint slot_cap;
    uint rotary_head;
    uint text_start;
    uint text_len;
    uint step_accum;
    float scale;
    float inv_heads;
};

// Opt-in alignment-head attention capture over `[text_start .. text_start + text_len]`.
// 1 threadgroup (256 threads = 8 simdgroups) per captured head; zero impact when disabled.
kernel void attend_align(device const half2 *proj [[buffer(0)]], device const float2 *q_norm [[buffer(1)]],
                         device const half2 *keys [[buffer(2)]], device float *out [[buffer(3)]],
                         constant AlignParams &p [[buffer(10)]],
                         uint tid [[thread_index_in_threadgroup]]) {
    uint lane = tid % 32, part = tid / 32;
    uint d = p.d_kv >> 16, kv = p.d_kv & 0xffffu;
    uint slot = p.slot_cap >> 16, capacity = p.slot_cap & 0xffffu;
    uint rotary = p.rotary_head >> 16, head = p.rotary_head & 0xffffu;
    uint step = p.step_accum >> 1, accum = p.step_accum & 1u;
    uint gqa = d / kv;
    uint kh = head / gqa;
    uint q_src = head * 32 + lane;
    uint base = kh * capacity * 32 + lane;
    float2 q = normalized_pair(proj[q_src], q_norm, lane, slot, rotary) * p.scale;

    float peak = -1e30f;
    for (uint k = part; k < p.text_len; k += 8) {
        float s = simd_sum(dot(q, float2(keys[base + (p.text_start + k) * 32])));
        peak = max(peak, s);
    }
    threadgroup float scratch[8];
    if (lane == 0)
        scratch[part] = peak;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
        float m = simd_max(scratch[lane % 8]);
        if (lane == 0)
            scratch[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float top = scratch[0];

    float sum = 0.f;
    for (uint k = part; k < p.text_len; k += 8) {
        float s = simd_sum(dot(q, float2(keys[base + (p.text_start + k) * 32])));
        sum += exp(s - top);
    }
    if (lane == 0)
        scratch[part] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
        float tot = simd_sum(lane < 8 ? scratch[lane] : 0.f);
        if (lane == 0)
            scratch[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_sum = (scratch[0] > 1e-12f) ? (p.inv_heads / scratch[0]) : 0.f;

    uint out_base = step * p.text_len;
    for (uint k = part; k < p.text_len; k += 8) {
        float s = simd_sum(dot(q, float2(keys[base + (p.text_start + k) * 32])));
        if (lane == 0) {
            float w = exp(s - top) * inv_sum;
            if (accum == 0)
                out[out_base + k] = w;
            else
                out[out_base + k] += w;
        }
    }
}

// Single-token / small-row fallback attention (used if prefill rows < 4).
kernel void attend(device const half2 *proj [[buffer(0)]], device const float2 *norm [[buffer(1)]],
                   device const half2 *keys [[buffer(2)]], device const half2 *vals [[buffer(3)]],
                   device half2 *out [[buffer(4)]], constant Attention &p [[buffer(10)]],
                   uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint lane = tid % 32, part = tid / 32, h = g.x;
    uint src = g.y * (p.d + p.kv) + h * 32 + lane;
    uint base = (h / (p.d / p.kv)) * p.capacity * 32 + lane;
    float2 q = normalized_pair(proj[src], norm, lane, p.slot + g.y, p.rotary) * (p.scale * 1.4426950408889634f);
    uint end = max(p.prefix, p.slot + g.y + 1);
    float peak = -1e30f, sum = 0;
    float2 result = 0;
    for (uint i = part; i < end; i += 8) {
        uint idx = base + i * 32;
        float score = simd_sum(dot(q, float2(keys[idx])));
        float next = max(peak, score), a = exp2(peak - next), b = exp2(score - next);
        result = result * a + b * float2(vals[idx]);
        sum = sum * a + b;
        peak = next;
    }
    threadgroup float2 terms[256], stats[8];
    terms[tid] = result;
    if (lane == 0)
        stats[part] = float2(peak, sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0) {
        float top = simd_max(stats[lane % 8].x);
        float2 value = 0;
        float total = 0;
        for (uint i = 0; i < 8; i++) {
            float w = exp2(stats[i].x - top);
            value += terms[i * 32 + lane] * w;
            total += stats[i].y * w;
        }
        float2 gate = float2(proj[src + p.d / 2]);
        out[g.y * p.d / 2 + h * 32 + lane] = half2(value / (total * (1.f + exp(-gate))));
    }
}

// Prefill bidirectional attention: tile 4 Q rows per threadgroup, sharing every K/V load 4x.
// Eight SIMD groups partition the KV sequence (identical reduction to attend).
kernel void attend_prefill(device const half2 *proj [[buffer(0)]], device const float2 *norm [[buffer(1)]],
                           device const half2 *keys [[buffer(2)]], device const half2 *vals [[buffer(3)]],
                           device half2 *out [[buffer(4)]], constant Attention &p [[buffer(10)]],
                           uint2 g [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    uint lane = tid % 32, part = tid / 32, h = g.x;
    uint row0 = g.y * 4;
    uint rows = p.prefix;
    uint stride = p.d + p.kv;
    uint base = (h / (p.d / p.kv)) * p.capacity * 32 + lane;
    float s_log2 = p.scale * 1.4426950408889634f;
    float2 q[4];
    float peak[4], sum[4];
    float2 result[4];
#pragma unroll
    for (uint q_i = 0; q_i < 4; ++q_i) {
        uint r = min(row0 + q_i, rows - 1);
        uint src = r * stride + h * 32 + lane;
        q[q_i] = normalized_pair(proj[src], norm, lane, p.slot + r, p.rotary) * s_log2;
        peak[q_i] = -1e30f;
        sum[q_i] = 0;
        result[q_i] = 0;
    }
    uint i = part;
    for (; i + 8 < rows; i += 16) {
        uint idx0 = base + i * 32;
        uint idx1 = idx0 + 256;
        float2 k0 = float2(keys[idx0]), k1 = float2(keys[idx1]);
        float2 v0 = float2(vals[idx0]), v1 = float2(vals[idx1]);
#pragma unroll
        for (uint q_i = 0; q_i < 4; ++q_i) {
            float s0 = simd_sum(dot(q[q_i], k0));
            float s1 = simd_sum(dot(q[q_i], k1));
            float next = max(peak[q_i], max(s0, s1));
            float a = exp2(peak[q_i] - next), b0 = exp2(s0 - next), b1 = exp2(s1 - next);
            result[q_i] = result[q_i] * a + b0 * v0 + b1 * v1;
            sum[q_i] = sum[q_i] * a + b0 + b1;
            peak[q_i] = next;
        }
    }
    if (i < rows) {
        uint idx = base + i * 32;
        float2 k = float2(keys[idx]);
        float2 v = float2(vals[idx]);
#pragma unroll
        for (uint q_i = 0; q_i < 4; ++q_i) {
            float score = simd_sum(dot(q[q_i], k));
            float next = max(peak[q_i], score);
            float a = exp2(peak[q_i] - next), b = exp2(score - next);
            result[q_i] = result[q_i] * a + b * v;
            sum[q_i] = sum[q_i] * a + b;
            peak[q_i] = next;
        }
    }
    threadgroup float2 terms[256], stats[8];
#pragma unroll
    for (uint q_i = 0; q_i < 4; ++q_i) {
        uint r = row0 + q_i;
        if (r >= rows)
            break;
        terms[tid] = result[q_i];
        if (lane == 0)
            stats[part] = float2(peak[q_i], sum[q_i]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (part == 0) {
            float top = simd_max(stats[lane % 8].x);
            float2 value = 0;
            float total = 0;
            for (uint i = 0; i < 8; i++) {
                float w = exp2(stats[i].x - top);
                value += terms[i * 32 + lane] * w;
                total += stats[i].y * w;
            }
            uint src = r * stride + h * 32 + lane;
            float2 gate = float2(proj[src + p.d / 2]);
            out[r * (p.d / 2) + h * 32 + lane] = half2(value / (total * (1.f + exp(-gate))));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void swiglu(device const half4 *src [[buffer(0)]], device half4 *dst [[buffer(1)]],
                   constant uint &width [[buffer(10)]], uint2 id [[thread_position_in_grid]]) {
    if (id.x >= width)
        return;
    uint base = id.y * 2 * width + id.x;
    float4 v = float4(src[base]);
    dst[id.y * width + id.x] = half4(v * float4(src[base + width]) / (1.f + exp(-v)));
}
