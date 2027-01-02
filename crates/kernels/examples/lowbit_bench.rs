use rustllm_kernels::*;
use std::time::Instant;

fn lcg(s: &mut u64) -> u32 { *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (*s >> 32) as u32 }

fn make_weight(ty: TensorType, rows: usize, cols: usize) -> Vec<u8> {
    let bb = ty.block_bytes().unwrap();
    let be = ty.block_elems().unwrap();
    let mut out = vec![0u8; rows * (cols / be) * bb];
    let mut st = 0x1234_5678u64;
    for v in out.iter_mut() { *v = (lcg(&mut st) & 0xff) as u8; }
    for i in 0..rows * (cols / be) {
        let off = i * bb;
        let (dpos, dmpos) = match ty {
            TensorType::Q2_K => (off + bb - 4, Some(off + bb - 2)),
            TensorType::Q3_K => (off + bb - 2, None),
            TensorType::IQ4_XS => (off, None),
            TensorType::IQ4_NL => (off, None),
            _ => (0, None),
        };
        out[dpos..dpos + 2].copy_from_slice(&f32_to_f16(0.004).to_le_bytes());
        if let Some(p) = dmpos { out[p..p + 2].copy_from_slice(&f32_to_f16(0.003).to_le_bytes()); }
    }
    out
}

fn main() {
    let rows = 1024usize; let cols = 2048usize;
    let x: Vec<f32> = (0..cols).map(|i| (i as f32 * 0.01).sin()).collect();
    for ty in [TensorType::Q2_K, TensorType::Q3_K, TensorType::IQ4_XS, TensorType::IQ4_NL] {
        let data = make_weight(ty, rows, cols);
        let mw = MatWeight::new(ty, &data, rows, cols).unwrap();
        let mut ms = [0.0f64; 2];
        for (bi, backend) in [KernelBackend::Auto, KernelBackend::F32Dequant].into_iter().enumerate() {
            let ctx = ComputeContext::new(backend, 2).unwrap();
            let mut scratch = QuantScratch::try_new(cols, 1).unwrap();
            let mut y = vec![0.0f32; rows];
            matvec(&ctx, &mw, &x, &mut y, &mut scratch).unwrap();
            let t0 = Instant::now();
            let iters = 10;
            for _ in 0..iters { matvec(&ctx, &mw, &x, &mut y, &mut scratch).unwrap(); }
            ms[bi] = t0.elapsed().as_secs_f64() / iters as f64;
        }
        let bytes = rows * cols * ty.block_bytes().unwrap() / ty.block_elems().unwrap();
        println!(
            "{:5}: auto {:.2} ms ({:.1} GB/s)  f32-dequant {:.2} ms -> {:.1}x faster",
            ty.name(), ms[0]*1000.0, bytes as f64 / ms[0] / 1e9, ms[1]*1000.0, ms[1]/ms[0]
        );
    }
}
