// Online-softmax tiled FlashAttention for GQA over an F32 GPU KV mirror.
// bindings: 0=q, 1=k, 2=v, 3=out, 7=params
// params: [n_head, n_kv, head_dim, total_len, start_pos, n_tokens, q_dim,
//          layer_kv_offset, max_seq, attn_scale_bits]

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> kbuf: array<f32>;
@group(0) @binding(2) var<storage, read> vbuf: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@group(0) @binding(7) var<storage, read> params: array<u32>;

var<workgroup> acc: array<f32, 256>;
var<workgroup> red: array<f32, 64>;
// sh[0]=running max, sh[1]=running sum, sh[2]=alpha, sh[3]=weight
var<workgroup> sh: array<f32, 4>;

@compute @workgroup_size(64)
fn flash_attn(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_id) lid3: vec3<u32>) {
    let ld = lid3.x;
    let n_head = params[0u];
    let n_kv = params[1u];
    let hd = params[2u];
    let start_pos = params[4u];
    let n_tokens = params[5u];
    let qd = params[6u];
    let layer_off = params[7u];
    let max_seq = params[8u];
    let scale = bitcast<f32>(params[9u]);
    let qh = wid.x % n_head;
    let t = wid.x / n_head;
    if (t >= n_tokens || hd > 256u) { return; }
    let total_len = start_pos + t + 1u;
    if (total_len > max_seq) { return; }
    let group = n_head / n_kv;
    let kvh = qh / group;
    let qbase = t * qd + qh * hd;
    let kbase = layer_off + (kvh * max_seq) * hd;
    let obase = qbase;
    for (var d = ld; d < hd; d = d + 64u) {
        acc[d] = 0.0;
    }
    if (ld == 0u) {
        sh[0] = -3.402823e38;
        sh[1] = 0.0;
        sh[2] = 1.0;
        sh[3] = 0.0;
    }
    workgroupBarrier();
    for (var p = 0u; p < total_len; p = p + 1u) {
        var part = 0.0;
        let kp = kbase + p * hd;
        for (var d = ld; d < hd; d = d + 64u) {
            part = part + q[qbase + d] * kbuf[kp + d];
        }
        red[ld] = part;
        workgroupBarrier();
        if (ld == 0u) {
            var s = 0.0;
            for (var i = 0u; i < 64u; i = i + 1u) {
                s = s + red[i];
            }
            s = s * scale;
            let mnew = max(sh[0], s);
            let alpha = exp(sh[0] - mnew);
            let w = exp(s - mnew);
            sh[0] = mnew;
            sh[1] = sh[1] * alpha + w;
            sh[2] = alpha;
            sh[3] = w;
        }
        workgroupBarrier();
        let alpha = sh[2];
        let w = sh[3];
        let vp = kbase + p * hd;
        for (var d = ld; d < hd; d = d + 64u) {
            acc[d] = acc[d] * alpha + w * vbuf[vp + d];
        }
        workgroupBarrier();
    }
    let inv = 1.0 / sh[1];
    for (var d = ld; d < hd; d = d + 64u) {
        out[obase + d] = acc[d] * inv;
    }
}
