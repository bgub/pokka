struct AttnParams {
    d_model: u32,
    num_heads: u32,
    num_kv_heads: u32,
    head_dim: u32,
    rope_dims: u32,
    capacity: u32,
    flags: u32,
    scale: f32,
}

struct AlignHeadParams {
    head: u32,
    accum: u32,
    inv_heads: f32,
    pad0: u32,
}

@group(0) @binding(0) var<uniform> ap: AttnParams;
@group(0) @binding(1) var<storage, read> proj_buf: array<f32>;
@group(0) @binding(2) var<storage, read> q_norm_w: array<f32>;
@group(0) @binding(3) var<storage, read> k_cache: array<f32>;
@group(0) @binding(4) var<uniform> pos: vec2u;
@group(0) @binding(5) var<uniform> hp: AlignHeadParams;
@group(0) @binding(6) var<uniform> align_range: vec4u; // (text_start, text_len, batch_step, 0)
@group(0) @binding(7) var<storage, read_write> align_out: array<f32>;

var<workgroup> al_scores: array<f32, 2048>;
var<workgroup> al_reduce: array<f32, 256>;
var<workgroup> al_smem: array<f32, 64>;
var<workgroup> al_q: array<f32, 64>;

@compute @workgroup_size(256)
fn attend_align(@builtin(local_invocation_id) lid: vec3<u32>) {
    let lane = lid.x;
    let d = lane % 64u;
    let h = hp.head;
    let heads_per_kv = ap.num_heads / ap.num_kv_heads;
    let kh = h / heads_per_kv;
    let has_qk = (ap.flags & 2u) != 0u;
    let text_start = align_range.x;
    let text_len = align_range.y;
    let batch_step = align_range.z;
    if (text_len == 0u || text_len > 2048u) { return; }

    let q_raw = proj_buf[h * 64u + d];
    var q_val = q_raw;
    if (has_qk) {
        if (lane < 64u) { al_smem[d] = q_raw * q_raw; }
        workgroupBarrier();
        if (lane < 32u) { al_smem[d] = al_smem[d] + al_smem[d + 32u]; }
        workgroupBarrier();
        if (lane < 16u) { al_smem[d] = al_smem[d] + al_smem[d + 16u]; }
        workgroupBarrier();
        if (lane < 8u) { al_smem[d] = al_smem[d] + al_smem[d + 8u]; }
        workgroupBarrier();
        if (lane < 4u) { al_smem[d] = al_smem[d] + al_smem[d + 4u]; }
        workgroupBarrier();
        if (lane < 2u) { al_smem[d] = al_smem[d] + al_smem[d + 2u]; }
        workgroupBarrier();
        let inv = inverseSqrt((al_smem[0] + al_smem[1]) / 64.0 + 1e-6);
        q_val = q_raw * inv * q_norm_w[d];
    }
    if (lane < 64u) { al_q[d] = q_val; }
    workgroupBarrier();
    var q_rot = q_val;
    if (d < ap.rope_dims) {
        let pair = d >> 1u;
        let is_odd = (d & 1u) == 1u;
        let freq = 1.0 / pow(10000.0, f32(2u * pair) / f32(ap.rope_dims));
        let ang = f32(pos.x) * freq;
        let c = cos(ang);
        let s = sin(ang);
        let x0 = al_q[2u * pair];
        let x1 = al_q[2u * pair + 1u];
        q_rot = select(x0 * c - x1 * s, x0 * s + x1 * c, is_odd);
    }
    workgroupBarrier();
    if (lane < 64u) { al_q[d] = q_rot * ap.scale; }
    workgroupBarrier();

    let base = kh * ap.capacity * 64u;
    var local_max = -1e30;
    for (var k = lane; k < text_len; k += 256u) {
        let t = text_start + k;
        var dotp = 0.0;
        for (var c = 0u; c < 64u; c++) {
            dotp = fma(al_q[c], k_cache[base + c * ap.capacity + t], dotp);
        }
        al_scores[k] = dotp;
        local_max = max(local_max, dotp);
    }
    al_reduce[lane] = local_max;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            al_reduce[lane] = max(al_reduce[lane], al_reduce[lane + stride]);
        }
        workgroupBarrier();
    }
    let top = al_reduce[0];

    var local_sum = 0.0;
    for (var k = lane; k < text_len; k += 256u) {
        let e = exp(al_scores[k] - top);
        al_scores[k] = e;
        local_sum += e;
    }
    al_reduce[lane] = local_sum;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lane < stride) {
            al_reduce[lane] = al_reduce[lane] + al_reduce[lane + stride];
        }
        workgroupBarrier();
    }
    let total = al_reduce[0];
    let inv_sum = select(0.0, hp.inv_heads / total, total > 1e-12);
    let out_base = batch_step * text_len;
    for (var k = lane; k < text_len; k += 256u) {
        let w = al_scores[k] * inv_sum;
        if (hp.accum == 0u) {
            align_out[out_base + k] = w;
        } else {
            align_out[out_base + k] = align_out[out_base + k] + w;
        }
    }
}
