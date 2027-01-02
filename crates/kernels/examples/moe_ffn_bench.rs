use rustllm_kernels::*;
use std::time::Instant;

fn lcg(s: &mut u64) -> u32 { *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (*s >> 32) as u32 }

fn make_q4k(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let nb = cols / 256;
    let mut out = vec![0u8; rows * nb * 144];
    let mut st = seed;
    for r in 0..rows {
        for b in 0..nb {
            let off = (r * nb + b) * 144;
            for k in 0..128 { out[off + 16 + k] = (lcg(&mut st) & 0xff) as u8; }
            out[off..off + 4].copy_from_slice(&[1, 1, 1, 1]);
            out[off + 4..off + 8].copy_from_slice(&[0, 0, 0, 0]);
            out[off + 8..off + 12].copy_from_slice(&[1, 1, 1, 1]);
            let d = f32_to_f16(0.02); let dm = f32_to_f16(0.01);
            out[off..off + 2].copy_from_slice(&d.to_le_bytes());
            out[off + 2..off + 4].copy_from_slice(&dm.to_le_bytes());
        }
    }
    out
}

fn main() {
    let ne = 2048usize; let width = 1024usize; let e = 8usize; let threads = 2usize;
    let gate_data: Vec<Vec<u8>> = (0..e).map(|i| make_q4k(width, ne, 10+i as u64)).collect();
    let up_data: Vec<Vec<u8>> = (0..e).map(|i| make_q4k(width, ne, 100+i as u64)).collect();
    let down_data: Vec<Vec<u8>> = (0..e).map(|i| make_q4k(ne, width, 200+i as u64)).collect();
    let ctx = ComputeContext::new(KernelBackend::Auto, threads).unwrap();
    let x: Vec<f32> = (0..ne).map(|i| ((i as f32) * 0.01).sin()).collect();
    let mut hidden = vec![0.0f32; e * width];
    let mut upb = vec![0.0f32; e * width];
    let mut downb = vec![0.0f32; e * ne];
    let gate_mws: Vec<MatWeight> = gate_data.iter().map(|d| MatWeight::new(TensorType::Q4_K, d, width, ne).unwrap()).collect();
    let up_mws: Vec<MatWeight> = up_data.iter().map(|d| MatWeight::new(TensorType::Q4_K, d, width, ne).unwrap()).collect();
    let down_mws: Vec<MatWeight> = down_data.iter().map(|d| MatWeight::new(TensorType::Q4_K, d, ne, width).unwrap()).collect();
    let mut quants: Vec<QuantScratch> = (0..4).map(|_| QuantScratch::new(ne.max(width), 1)).collect();
    let mut q8_k_in = vec![BlockQ8_K::default(); ne / 256];
    let mut q8_0_in = vec![BlockQ8_0::default(); ne / 32];
    let mut q8_k_hidden = vec![BlockQ8_K::default(); e * width / 256];
    let mut q8_0_hidden = vec![BlockQ8_0::default(); e * width / 32];

    let mut old_ms = 0.0f64;
    for it in 0..22 {
        let t0 = Instant::now();
        let hp = hidden.as_mut_ptr() as usize;
        let up_p = upb.as_mut_ptr() as usize;
        let dn_p = downb.as_mut_ptr() as usize;
        let qp = quants.as_mut_ptr() as usize;
        let g = &gate_mws; let u = &up_mws; let d = &down_mws;
        let x_ref: &[f32] = &x;
        ctx.parallel_for_limited(e, threads, |wid: usize, ui: usize| unsafe {
            let lane = wid.min(3);
            let h = std::slice::from_raw_parts_mut((hp as *mut f32).add(ui * width), width);
            let up = std::slice::from_raw_parts_mut((up_p as *mut f32).add(ui * width), width);
            let dn = std::slice::from_raw_parts_mut((dn_p as *mut f32).add(ui * ne), ne);
            let q = &mut *(qp as *mut QuantScratch).add(lane);
            let mut ys: [&mut [f32]; 2] = [h, up];
            matmul_multi_serial(&ctx, &[g[ui], u[ui]], x_ref, 1, &mut ys, q).unwrap();
            let (ga, ub) = ys.split_at_mut(1);
            silu_mul(&ctx, ga[0], ub[0]);
            let mut yd: [&mut [f32]; 1] = [dn];
            matmul_multi_serial(&ctx, &[d[ui]], ga[0], 1, &mut yd, q).unwrap();
        });
        if it >= 2 { old_ms += t0.elapsed().as_secs_f64(); }
    }
    old_ms /= 20.0;
    let old_down = downb.clone();
    println!("old per-token layer: {:.3} ms", old_ms * 1000.0);

    hidden.fill(0.0); upb.fill(0.0); downb.fill(0.0);
    let experts: Vec<MoeFfnExpert> = (0..e).map(|i| MoeFfnExpert { gate: gate_mws[i], up: up_mws[i], down: down_mws[i] }).collect();
    assert!(moe_ffn_supported(ctx.resolved(), TensorType::Q4_K, TensorType::Q4_K, TensorType::Q4_K, ne, width));
    let mut fused_ms = 0.0f64;
    for it in 0..22 {
        let mut sc = MoeDecodeScratch {
            hidden: &mut hidden,
            down: &mut downb,
            worker_up: &mut upb,
            q8_k_in: &mut q8_k_in,
            q8_0_in: &mut q8_0_in,
            q8_k_hidden: &mut q8_k_hidden,
            q8_0_hidden: &mut q8_0_hidden,
        };
        let t0 = Instant::now();
        let ok = moe_ffn_decode(&ctx, &experts, &x, &mut sc).unwrap();
        if it >= 2 { fused_ms += t0.elapsed().as_secs_f64(); }
        assert!(ok);
    }
    fused_ms /= 20.0;
    println!("fused per-token layer: {:.3} ms ({:.2}x)", fused_ms * 1000.0, old_ms / fused_ms);
    let mut max_diff = 0.0f32;
    for (a, b) in old_down.iter().zip(downb.iter()) { max_diff = max_diff.max((a - b).abs()); }
    println!("max diff old vs fused down: {:.6e}", max_diff);
}
