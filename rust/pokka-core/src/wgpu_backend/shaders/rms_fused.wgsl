struct NormParams {
    dim: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}
@group(0) @binding(0) var<uniform> np: NormParams;
@group(0) @binding(1) var<storage, read> delta: array<f32>;
@group(0) @binding(2) var<storage, read> post_w: array<f32>;
@group(0) @binding(3) var<storage, read> next_w: array<f32>;
@group(0) @binding(4) var<storage, read_write> x_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> norm_out: array<f32>;

var<workgroup> smem1: array<f32, 64>;
var<workgroup> smem2: array<f32, 64>;

@compute @workgroup_size(64)
fn rms_post_pre(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let dim = np.dim;
    let base = wg.y * dim;
    var ss1: f32 = 0.0;
    var i: u32 = tid;
    while (i < dim) {
        let v = delta[base + i];
        ss1 = fma(v, v, ss1);
        i = i + 64u;
    }
    smem1[tid] = ss1;
    workgroupBarrier();
    if (tid < 32u) { smem1[tid] = smem1[tid] + smem1[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { smem1[tid] = smem1[tid] + smem1[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { smem1[tid] = smem1[tid] + smem1[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { smem1[tid] = smem1[tid] + smem1[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { smem1[tid] = smem1[tid] + smem1[tid + 2u]; }
    workgroupBarrier();
    let inv1 = inverseSqrt((smem1[0] + smem1[1]) / f32(dim) + np.eps);

    var ss2: f32 = 0.0;
    i = tid;
    while (i < dim) {
        let a = x_buf[base + i] + delta[base + i] * inv1 * post_w[i];
        x_buf[base + i] = a;
        ss2 = fma(a, a, ss2);
        i = i + 64u;
    }
    smem2[tid] = ss2;
    workgroupBarrier();
    if (tid < 32u) { smem2[tid] = smem2[tid] + smem2[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { smem2[tid] = smem2[tid] + smem2[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { smem2[tid] = smem2[tid] + smem2[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { smem2[tid] = smem2[tid] + smem2[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { smem2[tid] = smem2[tid] + smem2[tid + 2u]; }
    workgroupBarrier();
    let inv2 = inverseSqrt((smem2[0] + smem2[1]) / f32(dim) + np.eps);

    i = tid;
    while (i < dim) {
        norm_out[base + i] = x_buf[base + i] * inv2 * next_w[i];
        i = i + 64u;
    }
}
