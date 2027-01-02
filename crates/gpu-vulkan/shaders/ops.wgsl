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
    // Sequential sum on thread 0 matches the CPU scalar reduction order
    // bit-for-bit, avoiding ill-conditioned drift in deep models.
    if (ld == 0u) {
        var t = 0.0;
        for (var i = 0u; i < n; i = i + 1u) {
            let v = a[i];
            t = t + v * v;
        }
        sh[0] = 1.0 / sqrt(t / f32(n) + eps);
    }
    workgroupBarrier();
    let inv = sh[0];
    for (var i = ld; i < n; i = i + 64u) {
        c[i] = a[i] * inv * b[i];
    }
}

@compute @workgroup_size(64)
fn rope(@builtin(global_invocation_id) gid: vec3<u32>) {
    // params: [n_tokens, n_heads, head_dim, rope_dim, layout(0=adjacent,1=neox)]
    let n_tokens = params[0u];
    let n_heads = params[1u];
    let head_dim = params[2u];
    let rope_dim = params[3u];
    let rope_layout = params[4u];
    let half = rope_dim / 2u;
    let idx = gid.x;
    let per_token = n_heads * half;
    if (idx >= n_tokens * per_token) { return; }
    let t = idx / per_token;
    let rem = idx % per_token;
    let j = rem % half;
    let h = rem / half;
    let base = (t * n_heads + h) * head_dim;
    var ia = base + j;
    var ib = base + half + j;
    if (rope_layout == 0u) {
        ia = base + 2u * j;
        ib = base + 2u * j + 1u;
    }
    let va = a[ia];
    let vb = a[ib];
    let cv = b[t * half + j];
    let sv = c[t * half + j];
    a[ia] = va * cv - vb * sv;
    a[ib] = va * sv + vb * cv;
}

@compute @workgroup_size(64)
fn rmsnorm_rows(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    // params: [rows, n, eps_bits]; one workgroup per row
    let row = wid.x;
    let rows = params[0u];
    let n = params[1u];
    let eps = bitcast<f32>(params[2u]);
    if (row >= rows) { return; }
    let ld = lid.x;
    let base = row * n;
    if (ld == 0u) {
        var t = 0.0;
        for (var i = 0u; i < n; i = i + 1u) {
            let v = a[base + i];
            t = t + v * v;
        }
        sh[0] = 1.0 / sqrt(t / f32(n) + eps);
    }
    workgroupBarrier();
    let inv = sh[0];
    for (var i = ld; i < n; i = i + 64u) {
        c[base + i] = a[base + i] * inv * b[i];
    }
}

@compute @workgroup_size(64)
fn bias_add(@builtin(global_invocation_id) gid: vec3<u32>) {
    // params: [batch, nrows]; a = out, b = bias
    let batch = params[0u];
    let nrows = params[1u];
    let idx = gid.x;
    if (idx >= batch * nrows) { return; }
    let row = idx % nrows;
    a[idx] = a[idx] + b[row];
}

@compute @workgroup_size(64)
fn swiglu(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = params[0u];
    let idx = gid.x;
    if (idx >= n) { return; }
    let x = a[idx];
    let y = b[idx];
    let ax = abs(x);
    let e = exp(-ax);
    let sig = select(e / (1.0 + e), 1.0 / (1.0 + e), x >= 0.0);
    c[idx] = (x * sig) * y;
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
