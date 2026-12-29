struct NormParams {
    dim: u32,
    eps: f32,
    pad0: u32,
    pad1: u32,
}

@group(0) @binding(0) var<uniform> np: NormParams;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

var<workgroup> nsmem: array<f32, 64>;

@compute @workgroup_size(64)
fn rms_norm_op(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let dim = np.dim;
    var ss: f32 = 0.0;
    var i: u32 = tid;
    while (i < dim) {
        let v = src[wg.y * dim + i];
        ss = fma(v, v, ss);
        i = i + 64u;
    }
    nsmem[tid] = ss;
    workgroupBarrier();
    if (tid < 32u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { nsmem[tid] = nsmem[tid] + nsmem[tid + 2u]; }
    workgroupBarrier();
    let inv = inverseSqrt((nsmem[0] + nsmem[1]) / f32(dim) + np.eps);
    i = tid;
    while (i < dim) {
        dst[wg.y * dim + i] = src[wg.y * dim + i] * inv * weight[i];
        i = i + 64u;
    }
}

@compute @workgroup_size(64)
fn swiglu_op(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let i = gid.x;
    let ff = np.dim;
    if (i >= ff) { return; }
    let g = src[gid.y * 2u * ff + i];
    let u = src[gid.y * 2u * ff + ff + i];
    dst[gid.y * ff + i] = (g / (1.0 + exp(-g))) * u;
}

@compute @workgroup_size(64)
fn add_silu_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= np.dim) { return; }
    let v = src[i] + weight[i];
    dst[i] = v / (1.0 + exp(-v));
}

@compute @workgroup_size(64)
fn add_vec_op(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= np.dim) { return; }
    dst[i] = src[i] + weight[i];
}

@compute @workgroup_size(64)
fn residual(@builtin(global_invocation_id) id: vec3u) {
    if (id.x < np.dim) {
        let i = id.y * np.dim + id.x;
        dst[i] += src[i];
    }
}
