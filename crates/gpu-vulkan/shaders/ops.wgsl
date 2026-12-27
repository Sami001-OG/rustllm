// Fused elementwise/reduction compute kernels (WGSL -> SPIR-V via naga).
// bindings: 0=a(rw), 1=b(read), 2=c(rw), 7=params(u32 words)

@group(0) @binding(0) var<storage, read_write> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(7) var<storage, read> params: array<u32>;

var<workgroup> red: array<f32, 64>;
var<workgroup> sh: array<f32, 4>;

@compute @workgroup_size(64)
fn rmsnorm(@builtin(local_invocation_id) lid: vec3<u32>) {
    let ld = lid.x;
    let n = params[0u];
    let eps = bitcast<f32>(params[1u]);
    var s = 0.0;
    for (var i = ld; i < n; i = i + 64u) {
        let v = a[i];
        s = s + v * v;
    }
    red[ld] = s;
    workgroupBarrier();
    if (ld == 0u) {
        var t = 0.0;
        for (var i = 0u; i < 64u; i = i + 1u) {
            t = t + red[i];
        }
        sh[0] = t;
    }
    workgroupBarrier();
    let inv = 1.0 / sqrt(sh[0] / f32(n) + eps);
    for (var i = ld; i < n; i = i + 64u) {
        c[i] = a[i] * inv * b[i];
    }
}

@compute @workgroup_size(64)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    // params: [n_heads, head_dim, rope_dim, layout(0=adjacent,1=neox)]
    let n_heads = params[0u];
    let head_dim = params[1u];
    let rope_dim = params[2u];
    let rope_layout = params[3u];
    let half = rope_dim / 2u;
    let idx = gid.x;
    if (idx >= n_heads * half) { return; }
    let j = idx % half;
    let h = idx / half;
    let base = h * head_dim;
    var ia = base + j;
    var ib = base + half + j;
    if (rope_layout == 0u) {
        ia = base + 2u * j;
        ib = base + 2u * j + 1u;
    }
    let va = a[ia];
    let vb = a[ib];
    let cv = b[j];
    let sv = c[j];
    a[ia] = va * cv - vb * sv;
    a[ib] = va * sv + vb * cv;
}

@compute @workgroup_size(64)
fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params[0u];
    let idx = gid.x;
    if (idx >= n) { return; }
    let x = a[idx];
    let y = b[idx];
    c[idx] = (x / (1.0 + exp(-x))) * y;
}

@compute @workgroup_size(64)
fn softmax(@builtin(local_invocation_id) lid: vec3<u32>) {
    let ld = lid.x;
    let n = params[0u];
    var local_max = -3.402823e38;
    for (var i = ld; i < n; i = i + 64u) {
        local_max = max(local_max, a[i]);
    }
    red[ld] = local_max;
    workgroupBarrier();
    if (ld == 0u) {
        var m = -3.402823e38;
        for (var i = 0u; i < 64u; i = i + 1u) {
            m = max(m, red[i]);
        }
        sh[0] = m;
    }
    workgroupBarrier();
    let m = sh[0];
    var local_sum = 0.0;
    for (var i = ld; i < n; i = i + 64u) {
        let e = exp(a[i] - m);
        a[i] = e;
        local_sum = local_sum + e;
    }
    red[ld] = local_sum;
    workgroupBarrier();
    if (ld == 0u) {
        var t = 0.0;
        for (var i = 0u; i < 64u; i = i + 1u) {
            t = t + red[i];
        }
        sh[1] = t;
    }
    workgroupBarrier();
    let inv = 1.0 / sh[1];
    for (var i = ld; i < n; i = i + 64u) {
        a[i] = a[i] * inv;
    }
}

@compute @workgroup_size(64)
fn add_residual(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params[0u];
    let idx = gid.x;
    if (idx >= n) { return; }
    a[idx] = a[idx] + b[idx];
}

@compute @workgroup_size(64)
fn axpy(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params[0u];
    let alpha = bitcast<f32>(params[1u]);
    let idx = gid.x;
    if (idx >= n) { return; }
    a[idx] = a[idx] + alpha * b[idx];
}

@compute @workgroup_size(64)
fn dot(@builtin(local_invocation_id) lid: vec3<u32>) {
    let ld = lid.x;
    let n = params[0u];
    var s = 0.0;
    for (var i = ld; i < n; i = i + 64u) {
        s = s + a[i] * b[i];
    }
    red[ld] = s;
    workgroupBarrier();
    if (ld == 0u) {
        var t = 0.0;
        for (var i = 0u; i < 64u; i = i + 1u) {
            t = t + red[i];
        }
        c[0] = t;
    }
}
