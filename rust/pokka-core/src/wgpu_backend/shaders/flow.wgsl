struct FlowOpParams {
    dim: u32,
    mod_offset: u32,
    has_affine: u32,
    eps: f32,
}

@group(0) @binding(0) var<uniform> fp: FlowOpParams;
@group(0) @binding(1) var<storage, read> x_buf: array<f32>;
@group(0) @binding(2) var<storage, read> ln_w: array<f32>;
@group(0) @binding(3) var<storage, read> ln_b: array<f32>;
@group(0) @binding(4) var<storage, read> mods: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_buf: array<f32>;

var<workgroup> fmean: array<f32, 64>;
var<workgroup> fvar: array<f32, 64>;

@compute @workgroup_size(64)
fn layernorm_mod(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let dim = fp.dim;
    var s: f32 = 0.0;
    var i: u32 = tid;
    while (i < dim) {
        s = s + x_buf[i];
        i = i + 64u;
    }
    fmean[tid] = s;
    workgroupBarrier();
    if (tid < 32u) { fmean[tid] = fmean[tid] + fmean[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { fmean[tid] = fmean[tid] + fmean[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { fmean[tid] = fmean[tid] + fmean[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { fmean[tid] = fmean[tid] + fmean[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { fmean[tid] = fmean[tid] + fmean[tid + 2u]; }
    workgroupBarrier();
    let mean = (fmean[0] + fmean[1]) / f32(dim);

    var v: f32 = 0.0;
    i = tid;
    while (i < dim) {
        let df = x_buf[i] - mean;
        v = fma(df, df, v);
        i = i + 64u;
    }
    fvar[tid] = v;
    workgroupBarrier();
    if (tid < 32u) { fvar[tid] = fvar[tid] + fvar[tid + 32u]; }
    workgroupBarrier();
    if (tid < 16u) { fvar[tid] = fvar[tid] + fvar[tid + 16u]; }
    workgroupBarrier();
    if (tid < 8u) { fvar[tid] = fvar[tid] + fvar[tid + 8u]; }
    workgroupBarrier();
    if (tid < 4u) { fvar[tid] = fvar[tid] + fvar[tid + 4u]; }
    workgroupBarrier();
    if (tid < 2u) { fvar[tid] = fvar[tid] + fvar[tid + 2u]; }
    workgroupBarrier();
    let inv = inverseSqrt((fvar[0] + fvar[1]) / f32(dim) + fp.eps);

    let sh_off = fp.mod_offset;
    let sc_off = fp.mod_offset + dim;
    i = tid;
    while (i < dim) {
        var h = (x_buf[i] - mean) * inv;
        if (fp.has_affine != 0u) {
            h = h * ln_w[i] + ln_b[i];
        }
        out_buf[i] = h * (1.0 + mods[sc_off + i]) + mods[sh_off + i];
        i = i + 64u;
    }
}

@compute @workgroup_size(64)
fn silu_inplace(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= fp.dim) { return; }
    let v = out_buf[i];
    out_buf[i] = v / (1.0 + exp(-v));
}

@compute @workgroup_size(64)
fn gated_res_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= fp.dim) { return; }
    let gt = mods[fp.mod_offset + 2u * fp.dim + i];
    out_buf[i] = out_buf[i] + gt * x_buf[i];
}
