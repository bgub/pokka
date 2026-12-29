struct GemvParams {
    in_dim: u32,
    out_dim: u32,
    n_groups: u32,
    has_bias: u32,
}

@group(0) @binding(0) var<uniform> gp: GemvParams;
@group(0) @binding(1) var<storage, read> x_in: array<f32>;
@group(0) @binding(2) var<storage, read> w_packed: array<u32>;
@group(0) @binding(3) var<storage, read> w_scales: array<f32>;
@group(0) @binding(4) var<storage, read> w_qbiases: array<f32>;
@group(0) @binding(5) var<storage, read> w_bias: array<f32>;
@group(0) @binding(6) var<storage, read_write> y_out: array<f32>;

var<workgroup> smem: array<f32, 64>;

// 4 rows per workgroup, 16 threads per row (each thread processes 4 elements per 64-element group).
@compute @workgroup_size(16, 4)
fn q4_gemv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x * 4u + lid.y;
    let tx = lid.x; // 0..16 -> 4 elements [4*tx .. 4*tx+3] within each 64-element group
    let sm_idx = lid.y * 16u + tx;
    var acc: f32 = 0.0;
    if (row < gp.out_dim) {
        let ng = gp.n_groups;
        let row_words = ng * 8u;
        let word_in_grp = tx >> 1u;      // 0..8
        let half_shift = (tx & 1u) * 16u; // 0 or 16
        let w_row_base = row * row_words;
        let s_row_base = row * ng;
        for (var g: u32 = 0u; g < ng; g = g + 1u) {
            let word = w_packed[w_row_base + g * 8u + word_in_grp] >> half_shift;
            let sc = w_scales[s_row_base + g];
            let qb = w_qbiases[s_row_base + g];
            let xb = g * 64u + tx * 4u;
            let q0 = f32(word & 0xFu);
            let q1 = f32((word >> 4u) & 0xFu);
            let q2 = f32((word >> 8u) & 0xFu);
            let q3 = f32((word >> 12u) & 0xFu);
            acc = fma(fma(q0, sc, qb), x_in[xb], acc);
            acc = fma(fma(q1, sc, qb), x_in[xb + 1u], acc);
            acc = fma(fma(q2, sc, qb), x_in[xb + 2u], acc);
            acc = fma(fma(q3, sc, qb), x_in[xb + 3u], acc);
        }
    }
    smem[sm_idx] = acc;
    workgroupBarrier();
    if (tx < 8u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 8u]; }
    workgroupBarrier();
    if (tx < 4u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 4u]; }
    workgroupBarrier();
    if (tx < 2u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 2u]; }
    workgroupBarrier();
    if (tx == 0u && row < gp.out_dim) {
        var res = smem[sm_idx] + smem[sm_idx + 1u];
        if (gp.has_bias != 0u) { res = res + w_bias[row]; }
        y_out[row] = res;
    }
}

// 4 rows per workgroup, 16 threads per row (each thread reads ONE coalesced u32 = 4 u8s per group).
@compute @workgroup_size(16, 4)
fn q8_gemv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x * 4u + lid.y;
    let tx = lid.x; // 0..16 -> 1 u32 = 4 bytes = 4 elements per 64-element group
    let sm_idx = lid.y * 16u + tx;
    var acc: f32 = 0.0;
    if (row < gp.out_dim) {
        let ng = gp.n_groups;
        let row_words = ng * 16u;
        let w_row_base = row * row_words;
        let s_row_base = row * ng;
        for (var g: u32 = 0u; g < ng; g = g + 1u) {
            let word = w_packed[w_row_base + g * 16u + tx];
            let sc = w_scales[s_row_base + g];
            let qb = w_qbiases[s_row_base + g];
            let xb = g * 64u + tx * 4u;
            let q0 = f32(word & 0xFFu);
            let q1 = f32((word >> 8u) & 0xFFu);
            let q2 = f32((word >> 16u) & 0xFFu);
            let q3 = f32((word >> 24u) & 0xFFu);
            acc = fma(fma(q0, sc, qb), x_in[xb], acc);
            acc = fma(fma(q1, sc, qb), x_in[xb + 1u], acc);
            acc = fma(fma(q2, sc, qb), x_in[xb + 2u], acc);
            acc = fma(fma(q3, sc, qb), x_in[xb + 3u], acc);
        }
    }
    smem[sm_idx] = acc;
    workgroupBarrier();
    if (tx < 8u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 8u]; }
    workgroupBarrier();
    if (tx < 4u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 4u]; }
    workgroupBarrier();
    if (tx < 2u) { smem[sm_idx] = smem[sm_idx] + smem[sm_idx + 2u]; }
    workgroupBarrier();
    if (tx == 0u && row < gp.out_dim) {
        var res = smem[sm_idx] + smem[sm_idx + 1u];
        if (gp.has_bias != 0u) { res = res + w_bias[row]; }
        y_out[row] = res;
    }
}

@compute @workgroup_size(64)
fn f32_gemv(
    @builtin(workgroup_id) wg: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let row = wg.x;
    if (row >= gp.out_dim) { return; }
    let tid = lid.x;
    let in_dim = gp.in_dim;
    var acc: f32 = 0.0;
    let row_base = row * in_dim;
    var i: u32 = tid;
    while (i < in_dim) {
        // w_scales holds dense f32 weights for f32_gemv
        acc = fma(w_scales[row_base + i], x_in[i], acc);
        i = i + 64u;
    }
    smem[tid] = acc;
    workgroupBarrier();
    if (tid < 32u) { smem[tid] = smem[tid] + smem[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { smem[tid] = smem[tid] + smem[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { smem[tid] = smem[tid] + smem[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { smem[tid] = smem[tid] + smem[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { smem[tid] = smem[tid] + smem[tid + 2u]; }
    workgroupBarrier();
    if (tid == 0u) {
        var res = smem[0] + smem[1];
        if (gp.has_bias != 0u) { res = res + w_bias[row]; }
        y_out[row] = res;
    }
}
