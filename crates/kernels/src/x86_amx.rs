//! Intel AMX int8 prefill GEMM for Q4_K and Q6_K matrices.
//!
//! Rust stdarch does not yet expose stable AMX tile intrinsics, so the tile
//! instructions are emitted through inline assembly. Weights are prepacked at
//! load time into 16-output-row by K-group expanded int8 tiles (VNNI layout),
//! plus pre-unpacked int32 scales/mins and f32 d/dmin metadata. Q8_K
//! activations are staged into 16-token A tiles once per matmul.
#![cfg(target_arch = "x86_64")]
#![allow(clippy::too_many_arguments)]

use crate::quant::*;
use core::arch::asm;
use core::arch::x86_64::*;
use bytemuck::Zeroable;
use std::cell::Cell;


#[repr(C, align(64))]
struct TileConfig {
    palette: u8,
    start: u8,
    reserved: [u8; 14],
    colsb: [u16; 16],
    rows: [u8; 16],
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct AmxBytes(pub [u8; 64]);
unsafe impl bytemuck::Zeroable for AmxBytes {
    fn zeroed() -> Self {
        Self([0; 64])
    }
}
unsafe impl bytemuck::Pod for AmxBytes {}

/// 64-byte aligned AMX packed weight storage.
pub struct AmxPacked(Vec<AmxBytes>);

impl AmxPacked {
    pub fn as_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.0)
    }
    pub fn len(&self) -> usize {
        self.0.len() * 64
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Q4AmxBlock {
    pub qs: [u8; 8 * 512],
    pub scales: [i32; 128],
    pub mins: [i32; 128],
    pub d: [f32; 16],
    pub dmin: [f32; 16],
}
unsafe impl bytemuck::Zeroable for Q4AmxBlock {
    fn zeroed() -> Self {
        // All fields are valid at zero; pad bytes are covered by the size assert.
        unsafe { core::mem::zeroed() }
    }
}
unsafe impl bytemuck::Pod for Q4AmxBlock {}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Q6AmxBlock {
    pub qs: [u8; 16 * 256],
    pub scales: [i32; 256],
    pub d: [f32; 16],
}
unsafe impl bytemuck::Zeroable for Q6AmxBlock {
    fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
unsafe impl bytemuck::Pod for Q6AmxBlock {}

const _: () = {
    assert!(core::mem::size_of::<TileConfig>() == 64);
    assert!(core::mem::size_of::<Q4AmxBlock>() == 5248);
    assert!(core::mem::size_of::<Q6AmxBlock>() == 5184);
    assert!(core::mem::size_of::<Q4AmxBlock>().is_multiple_of(64));
    assert!(core::mem::size_of::<Q6AmxBlock>().is_multiple_of(64));
};

pub fn requested() -> bool {
    #[cfg(target_os = "linux")]
    {
        let mut state = PERM_STATE.with(|s| s.get());
        if state == 0 {
            if request_xtiledata() {
                state = 1;
            } else {
                return false;
            }
            PERM_STATE.with(|s| s.set(state));
        }
        true
    }
    #[cfg(not(target_os = "linux"))]
    {
        false
    }
}

#[cfg(target_os = "linux")]
fn request_xtiledata() -> bool {
    // SYS_arch_prctl=158, ARCH_REQ_XCOMP_PERM=0x1023, XFEATURE_XTILEDATA=18.
    let ret: i64;
    unsafe {
        asm!(
            "syscall",
            in("rax") 158i64,
            in("rdi") 0x1023i64,
            in("rsi") 18i64,
            lateout("rcx") _,
            lateout("r11") _,
            lateout("rax") ret,
            options(nostack)
        );
    }
    if std::env::var_os("RUSTLLM_AMX_DEBUG").is_some() {
        eprintln!("AMX arch_prctl ret={ret}");
    }
    ret == 0
}

thread_local! {
    static PERM_STATE: Cell<u8> = const { Cell::new(0) };
    static CFG_STATE: Cell<u8> = const { Cell::new(0) };
}

#[cfg(target_os = "linux")]
fn cpu_has_amx() -> bool {
    let r = __cpuid_count(7, 0);
    (r.edx & (1 << 24)) != 0 && (r.edx & (1 << 25)) != 0
}

#[cfg(not(target_os = "linux"))]
fn cpu_has_amx() -> bool {
    false
}

pub fn available() -> bool {
    x86_available()
        && cpu_has_amx()
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && requested()
}

#[inline]
fn x86_available() -> bool {
    cfg!(target_os = "linux")
}

#[cfg(not(target_os = "linux"))]
fn request_xtiledata() -> bool {
    false
}

#[target_feature(enable = "avx2,avx512f,avx512bw")]
unsafe fn ensure_tiles(q4: bool) {
    let want = if q4 { 1u8 } else { 2u8 };
    let have = CFG_STATE.with(|s| s.get());
    if have == want {
        return;
    }
    let _ = request_xtiledata();
    let kb: usize = if q4 { 32 } else { 16 };
    let mut tc = TileConfig {
        palette: 1,
        start: 0,
        reserved: [0; 14],
        colsb: [0; 16],
        rows: [0; 16],
    };
    tc.rows[0] = (kb / 4) as u8;
    tc.colsb[0] = 64;
    tc.rows[1] = (kb / 4) as u8;
    tc.colsb[1] = 64;
    tc.rows[2] = 16;
    tc.colsb[2] = kb as u16;
    tc.rows[3] = 16;
    tc.colsb[3] = kb as u16;
    for t in 4..8 {
        tc.rows[t] = 16;
        tc.colsb[t] = 64;
    }
    let p = &tc as *const TileConfig;
    if std::env::var_os("RUSTLLM_AMX_DEBUG").is_some() {
        eprintln!("AMX ensure_tiles q4={q4} kb={kb} rows={:?} colsb={:?}", tc.rows, tc.colsb);
    }
    asm!("ldtilecfg ({})", in(reg) p, options(nostack, readonly, att_syntax));
    if std::env::var_os("RUSTLLM_AMX_DEBUG").is_some() {
        eprintln!("AMX ldtilecfg done");
    }
    CFG_STATE.with(|s| s.set(want));
}

#[inline(always)]
unsafe fn load_b(tile: u8, ptr: *const u8) {
    match tile {
        0 => asm!("tileloadd ({0},{1}), %tmm0", in(reg) ptr, in(reg) 64usize, options(nostack, readonly, att_syntax)),
        1 => asm!("tileloadd ({0},{1}), %tmm1", in(reg) ptr, in(reg) 64usize, options(nostack, readonly, att_syntax)),
        _ => unreachable!(),
    }
}

#[inline(always)]
unsafe fn load_a(tile: u8, ptr: *const u8, stride: usize) {
    let dbg = std::env::var_os("RUSTLLM_AMX_DEBUG").is_some();
    if dbg { eprintln!("AMX load_a enter tile={tile} ptr={:p} align={} stride={stride}", ptr, (ptr as usize) & 63); }
    match tile {
        2 => asm!("tileloadd ({0},{1}), %tmm2", in(reg) ptr, in(reg) stride, options(nostack, readonly, att_syntax)),
        3 => asm!("tileloadd ({0},{1}), %tmm3", in(reg) ptr, in(reg) stride, options(nostack, readonly, att_syntax)),
        _ => unreachable!(),
    }
    if dbg { eprintln!("AMX load_a exit tile={tile}"); }
}

#[inline(always)]
unsafe fn zero_tile(tile: u8) {
    match tile {
        4 => asm!("tilezero %tmm4", options(nostack, att_syntax)),
        5 => asm!("tilezero %tmm5", options(nostack, att_syntax)),
        6 => asm!("tilezero %tmm6", options(nostack, att_syntax)),
        7 => asm!("tilezero %tmm7", options(nostack, att_syntax)),
        _ => unreachable!(),
    }
}

#[inline(always)]
unsafe fn dpbssd(c: u8, a: u8, b: u8) {
    match (c, a, b) {
        (4, 2, 0) => asm!("tdpbssd %tmm0, %tmm2, %tmm4", options(nostack, att_syntax)),
        (5, 3, 0) => asm!("tdpbssd %tmm0, %tmm3, %tmm5", options(nostack, att_syntax)),
        (6, 2, 1) => asm!("tdpbssd %tmm1, %tmm2, %tmm6", options(nostack, att_syntax)),
        (7, 3, 1) => asm!("tdpbssd %tmm1, %tmm3, %tmm7", options(nostack, att_syntax)),
        _ => unreachable!(),
    }
}

#[inline(always)]
unsafe fn store_c(tile: u8, ptr: *mut i32) {
    match tile {
        4 => asm!("tilestored %tmm4, ({0},{1})", in(reg) ptr, in(reg) 64usize, options(nostack, att_syntax, preserves_flags)),
        5 => asm!("tilestored %tmm5, ({0},{1})", in(reg) ptr, in(reg) 64usize, options(nostack, att_syntax, preserves_flags)),
        6 => asm!("tilestored %tmm6, ({0},{1})", in(reg) ptr, in(reg) 64usize, options(nostack, att_syntax, preserves_flags)),
        7 => asm!("tilestored %tmm7, ({0},{1})", in(reg) ptr, in(reg) 64usize, options(nostack, att_syntax, preserves_flags)),
        _ => unreachable!(),
    }
}

/// Expand a Q4_K tensor into AMX-ready tiles. Requires `nrows` multiple of 32.
pub fn pack_q4(data: &[u8], nrows: usize, ncols: usize) -> Result<AmxPacked, String> {
    if nrows == 0 || !nrows.is_multiple_of(32) || ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err("AMX Q4_K needs rows multiple of 32 and cols multiple of 256".into());
    }
    let nb = ncols / QK_K;
    let need = nrows.checked_mul(nb).and_then(|v| v.checked_mul(144)).ok_or("Q4_K size overflow")?;
    if data.len() != need {
        return Err(format!("Q4_K raw length {} != {need}", data.len()));
    }
    let tiles = nrows / 16;
    let blocks = tiles * nb;
    let chunks = blocks * (core::mem::size_of::<Q4AmxBlock>() / 64);
    let mut storage: Vec<AmxBytes> = Vec::new();
    storage.try_reserve_exact(chunks).map_err(|_| "AMX Q4_K allocation failed".to_string())?;
    storage.resize(chunks, AmxBytes::zeroed());
    let out: &mut [Q4AmxBlock] = unsafe {
        core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<Q4AmxBlock>(), blocks)
    };
    for g in 0..tiles {
        for b in 0..nb {
            let dst = &mut out[g * nb + b];
            for n in 0..16 {
                let row = g * 16 + n;
                let raw = &data[(row * nb + b) * 144..][..144];
                dst.d[n] = f16_to_f32(u16::from_le_bytes([raw[0], raw[1]]));
                dst.dmin[n] = f16_to_f32(u16::from_le_bytes([raw[2], raw[3]]));
                let sc: [u8; K_SCALE_SIZE] = raw[4..16].try_into().unwrap();
                for s in 0..8 {
                    let (scale, min) = get_scale_min_k4(s, &sc);
                    dst.scales[s * 16 + n] = scale as i32;
                    dst.mins[s * 16 + n] = min as i32;
                    for kk in 0..32 {
                        let col = s * 32 + kk;
                        let c = col / 64;
                        let rem = col % 64;
                        let v = if rem < 32 {
                            raw[16 + c * 32 + rem] & 0x0f
                        } else {
                            raw[16 + c * 32 + rem - 32] >> 4
                        };
                        let k4 = kk / 4;
                        let j = kk % 4;
                        dst.qs[s * 512 + (k4 * 16 + n) * 4 + j] = v;
                    }
                }
            }
        }
    }
    Ok(AmxPacked(storage))
}

#[inline]
fn q6_value(raw: &[u8], col: usize) -> i8 {
    let ql = &raw[0..128];
    let qh = &raw[128..192];
    let h = col / 128;
    let l = col % 128;
    let q = if l < 32 {
        (ql[h * 64 + l] & 0x0f) | ((qh[h * 32 + l] & 3) << 4)
    } else if l < 64 {
        let idx = l - 32;
        (ql[h * 64 + 32 + idx] & 0x0f) | (((qh[h * 32 + idx] >> 2) & 3) << 4)
    } else if l < 96 {
        let idx = l - 64;
        (ql[h * 64 + idx] >> 4) | (((qh[h * 32 + idx] >> 4) & 3) << 4)
    } else {
        let idx = l - 96;
        (ql[h * 64 + 32 + idx] >> 4) | (((qh[h * 32 + idx] >> 6) & 3) << 4)
    };
    (q as i32 - 32) as i8
}

/// Expand a Q6_K tensor into AMX-ready signed int8 tiles. Requires rows multiple of 32.
pub fn pack_q6(data: &[u8], nrows: usize, ncols: usize) -> Result<AmxPacked, String> {
    if nrows == 0 || !nrows.is_multiple_of(32) || ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err("AMX Q6_K needs rows multiple of 32 and cols multiple of 256".into());
    }
    let nb = ncols / QK_K;
    let need = nrows.checked_mul(nb).and_then(|v| v.checked_mul(210)).ok_or("Q6_K size overflow")?;
    if data.len() != need {
        return Err(format!("Q6_K raw length {} != {need}", data.len()));
    }
    let tiles = nrows / 16;
    let blocks = tiles * nb;
    let chunks = blocks * (core::mem::size_of::<Q6AmxBlock>() / 64);
    let mut storage: Vec<AmxBytes> = Vec::new();
    storage.try_reserve_exact(chunks).map_err(|_| "AMX Q6_K allocation failed".to_string())?;
    storage.resize(chunks, AmxBytes::zeroed());
    let out: &mut [Q6AmxBlock] = unsafe {
        core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<Q6AmxBlock>(), blocks)
    };
    for g in 0..tiles {
        for b in 0..nb {
            let dst = &mut out[g * nb + b];
            for n in 0..16 {
                let row = g * 16 + n;
                let raw = &data[(row * nb + b) * 210..][..210];
                dst.d[n] = f16_to_f32(u16::from_le_bytes([raw[208], raw[209]]));
                for s in 0..16 {
                    dst.scales[s * 16 + n] = raw[192 + s] as i8 as i32;
                    for kk in 0..16 {
                        let v = q6_value(raw, s * 16 + kk) as u8;
                        let k4 = kk / 4;
                        let j = kk % 4;
                        dst.qs[s * 256 + (k4 * 16 + n) * 4 + j] = v;
                    }
                }
            }
        }
    }
    Ok(AmxPacked(storage))
}

/// Total bytes needed to stage A tiles for a batch: same for Q4_K and Q6_K.
pub fn staged_a_bytes(batch: usize, ncols: usize) -> usize {
    batch.div_ceil(16) * ncols * 16
}

/// Stage Q8_K activations into 16-token A tiles. `out` must have `staged_a_bytes` bytes,
/// aligned to 64 bytes.
pub unsafe fn stage_a(
    ty: TensorType,
    y: &[BlockQ8_K],
    nb: usize,
    batch: usize,
    out: &mut [u8],
) {
    let groups = if ty == TensorType::Q4_K { 8 } else { 16 };
    let kb = if ty == TensorType::Q4_K { 32 } else { 16 };
    let tile_bytes = 16 * kb;
    let token_blocks = batch.div_ceil(16);
    for tb in 0..token_blocks {
        for b in 0..nb {
            for s in 0..groups {
                let dst = out.as_mut_ptr().add(((tb * nb + b) * groups + s) * tile_bytes);
                for m in 0..16 {
                    let row = tb * 16 + m;
                    let d = dst.add(m * kb);
                    if row < batch {
                        let src = y[row * nb + b].qs.as_ptr().add(b * QK_K + s * kb);
                        core::ptr::copy_nonoverlapping(src.cast::<u8>(), d, kb);
                    } else {
                        core::ptr::write_bytes(d, 0, kb);
                    }
                }
            }
        }
    }
}

#[repr(C, align(64))]
struct CPlane([i32; 16 * 16]);

#[repr(C, align(64))]
struct FPlane([[f32; 32]; 32]);

#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
pub unsafe fn gemm_q4(
    packed: &[u8],
    a: &[u8],
    y: &[BlockQ8_K],
    nb: usize,
    batch: usize,
    rows: usize,
    out: *mut f32,
    stride: usize,
) {
    ensure_tiles(true);
    let blocks: &[Q4AmxBlock] = core::slice::from_raw_parts(
        packed.as_ptr().cast::<Q4AmxBlock>(),
        packed.len() / core::mem::size_of::<Q4AmxBlock>(),
    );
    let ap = a.as_ptr();
    let token_blocks = batch.div_ceil(16);
    let mut cplane = CPlane([0; 256]);
    let mut ac = FPlane([[0.0; 32]; 32]);
    for rg in 0..rows / 32 {
        let base_half = (rg * 2) * nb;
        for m in 0..batch {
            ac.0[m] = [0.0f32; 32];
        }
        for b in 0..nb {
            let b0 = &blocks[base_half + b];
            let b1 = &blocks[base_half + nb + b];
            let mut sumi = [[0i32; 16]; 64];
            for g in 0..8 {
                static DBG_ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                let dbg = std::env::var_os("RUSTLLM_AMX_DEBUG").is_some()
                    && !DBG_ONCE.swap(true, std::sync::atomic::Ordering::Relaxed);
                load_b(0, b0.qs.as_ptr().add(g * 512));
                load_b(1, b1.qs.as_ptr().add(g * 512));
                if dbg { eprintln!("AMX load_b ok"); }
                for tb in 0..token_blocks {
                    let aptr = ap.add(((tb * nb + b) * 8 + g) * 512);
                    if tb == 0 {
                        load_a(2, aptr, 32);
                    } else {
                        load_a(3, aptr, 32);
                    }
                }
                if dbg { eprintln!("AMX load_a ok"); }
                let sc0 = _mm512_loadu_si512(b0.scales.as_ptr().add(g * 16) as *const __m512i);
                let sc1 = _mm512_loadu_si512(b1.scales.as_ptr().add(g * 16) as *const __m512i);
                for tb in 0..token_blocks {
                    let (a_tile, c_left, c_right) = if tb == 0 { (2u8, 4u8, 6u8) } else { (3u8, 5u8, 7u8) };
                    let mlim = (batch - tb * 16).min(16);
                    for half in 0..2 {
                        let ct = if half == 0 { c_left } else { c_right };
                        let sc = if half == 0 { sc0 } else { sc1 };
                        zero_tile(ct);
                        if dbg { eprintln!("AMX zero_tile ok"); }
                        dpbssd(ct, a_tile, half as u8);
                        if dbg { eprintln!("AMX dpbssd ok"); }
                        store_c(ct, cplane.0.as_mut_ptr());
                        if dbg { eprintln!("AMX store_c ok C={:?} sc={:?} mn={:?} d={:?} dm={:?}", &cplane.0[..4], &b0.scales[..4], &b0.mins[..4], &b0.d[..2], &b0.dmin[..2]); }
                        let base_s = (tb * 2 + half) * 16;
                        for m in 0..mlim {
                            let src = _mm512_loadu_si512(cplane.0.as_ptr().add(m * 16) as *const __m512i);
                            let prod = _mm512_mullo_epi32(src, sc);
                            let dst = sumi[base_s + m].as_mut_ptr();
                            let cur = _mm512_loadu_si512(dst as *const __m512i);
                            _mm512_storeu_si512(dst as *mut __m512i, _mm512_add_epi32(cur, prod));
                        }
                    }
                }
            }
            // Fold scales and mins into fp32 accumulators.
            for tb in 0..token_blocks {
                let mlim = (batch - tb * 16).min(16);
                for m in 0..mlim {
                    let row = tb * 16 + m;
                    let yb = &*y.as_ptr().add(row * nb + b);
                    let dy = yb.d;
                    let pair = [
                        (yb.bsums[0] as i32 + yb.bsums[1] as i32),
                        (yb.bsums[2] as i32 + yb.bsums[3] as i32),
                        (yb.bsums[4] as i32 + yb.bsums[5] as i32),
                        (yb.bsums[6] as i32 + yb.bsums[7] as i32),
                        (yb.bsums[8] as i32 + yb.bsums[9] as i32),
                        (yb.bsums[10] as i32 + yb.bsums[11] as i32),
                        (yb.bsums[12] as i32 + yb.bsums[13] as i32),
                        (yb.bsums[14] as i32 + yb.bsums[15] as i32),
                    ];
                    let dvec0 = _mm512_mul_ps(_mm512_loadu_ps(b0.d.as_ptr()), _mm512_set1_ps(dy));
                    let dmvec0 = _mm512_mul_ps(_mm512_loadu_ps(b0.dmin.as_ptr()), _mm512_set1_ps(dy));
                    let dvec1 = _mm512_mul_ps(_mm512_loadu_ps(b1.d.as_ptr()), _mm512_set1_ps(dy));
                    let dmvec1 = _mm512_mul_ps(_mm512_loadu_ps(b1.dmin.as_ptr()), _mm512_set1_ps(dy));
                    for half in 0..2 {
                        let blk = if half == 0 { b0 } else { b1 };
                        let mut minv = _mm512_setzero_si512();
                        for g in 0..8 {
                            let mn = _mm512_loadu_si512(blk.mins.as_ptr().add(g * 16) as *const __m512i);
                            minv = _mm512_add_epi32(minv, _mm512_mullo_epi32(mn, _mm512_set1_epi32(pair[g])));
                        }
                        let ti = (tb * 2 + half) * 16 + m;
                        let sv = _mm512_cvtepi32_ps(_mm512_loadu_si512(sumi[ti].as_ptr() as *const __m512i));
                        let mv = _mm512_cvtepi32_ps(minv);
                        let dv = if half == 0 { dvec0 } else { dvec1 };
                        let dm = if half == 0 { dmvec0 } else { dmvec1 };
                        let ap = ac.0[row].as_mut_ptr().add(half * 16);
                        let mut v = _mm512_loadu_ps(ap);
                        v = _mm512_fmadd_ps(sv, dv, v);
                        v = _mm512_fnmadd_ps(mv, dm, v);
                        _mm512_storeu_ps(ap, v);
                    }
                }
            }
        }
        for m in 0..batch {
            for half in 0..2 {
                _mm512_storeu_ps(
                    out.add(m * stride + rg * 32 + half * 16),
                    _mm512_loadu_ps(ac.0[m].as_ptr().add(half * 16)),
                );
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw")]
pub unsafe fn gemm_q6(
    packed: &[u8],
    a: &[u8],
    y: &[BlockQ8_K],
    nb: usize,
    batch: usize,
    rows: usize,
    out: *mut f32,
    stride: usize,
) {
    ensure_tiles(false);
    let blocks: &[Q6AmxBlock] = core::slice::from_raw_parts(
        packed.as_ptr().cast::<Q6AmxBlock>(),
        packed.len() / core::mem::size_of::<Q6AmxBlock>(),
    );
    let ap = a.as_ptr();
    let token_blocks = batch.div_ceil(16);
    let mut cplane = CPlane([0; 256]);
    let mut ac = FPlane([[0.0; 32]; 32]);
    for rg in 0..rows / 32 {
        let base_half = (rg * 2) * nb;
        for m in 0..batch {
            ac.0[m] = [0.0f32; 32];
        }
        for b in 0..nb {
            let b0 = &blocks[base_half + b];
            let b1 = &blocks[base_half + nb + b];
            let mut sumi = [[0i32; 16]; 64];
            for g in 0..16 {
                load_b(0, b0.qs.as_ptr().add(g * 256));
                load_b(1, b1.qs.as_ptr().add(g * 256));
                for tb in 0..token_blocks {
                    let aptr = ap.add(((tb * nb + b) * 16 + g) * 256);
                    if tb == 0 {
                        load_a(2, aptr, 16);
                    } else {
                        load_a(3, aptr, 16);
                    }
                }
                let sc0 = _mm512_loadu_si512(b0.scales.as_ptr().add(g * 16) as *const __m512i);
                let sc1 = _mm512_loadu_si512(b1.scales.as_ptr().add(g * 16) as *const __m512i);
                for tb in 0..token_blocks {
                    let (a_tile, c_left, c_right) = if tb == 0 { (2u8, 4u8, 6u8) } else { (3u8, 5u8, 7u8) };
                    let mlim = (batch - tb * 16).min(16);
                    for half in 0..2 {
                        let ct = if half == 0 { c_left } else { c_right };
                        let sc = if half == 0 { sc0 } else { sc1 };
                        zero_tile(ct);
                        dpbssd(ct, a_tile, half as u8);
                        store_c(ct, cplane.0.as_mut_ptr());
                        let base_s = (tb * 2 + half) * 16;
                        for m in 0..mlim {
                            let src = _mm512_loadu_si512(cplane.0.as_ptr().add(m * 16) as *const __m512i);
                            let prod = _mm512_mullo_epi32(src, sc);
                            let dst = sumi[base_s + m].as_mut_ptr();
                            let cur = _mm512_loadu_si512(dst as *const __m512i);
                            _mm512_storeu_si512(dst as *mut __m512i, _mm512_add_epi32(cur, prod));
                        }
                    }
                }
            }
            for tb in 0..token_blocks {
                let mlim = (batch - tb * 16).min(16);
                for m in 0..mlim {
                    let row = tb * 16 + m;
                    let dy = y[row * nb + b].d;
                    let dvec0 = _mm512_mul_ps(_mm512_loadu_ps(b0.d.as_ptr()), _mm512_set1_ps(dy));
                    let dvec1 = _mm512_mul_ps(_mm512_loadu_ps(b1.d.as_ptr()), _mm512_set1_ps(dy));
                    for half in 0..2 {
                        let ti = (tb * 2 + half) * 16 + m;
                        let sv = _mm512_cvtepi32_ps(_mm512_loadu_si512(sumi[ti].as_ptr() as *const __m512i));
                        let dv = if half == 0 { dvec0 } else { dvec1 };
                        let ap = ac.0[row].as_mut_ptr().add(half * 16);
                        let v = _mm512_fmadd_ps(sv, dv, _mm512_loadu_ps(ap));
                        _mm512_storeu_ps(ap, v);
                    }
                }
            }
        }
        for m in 0..batch {
            for half in 0..2 {
                _mm512_storeu_ps(
                    out.add(m * stride + rg * 32 + half * 16),
                    _mm512_loadu_ps(ac.0[m].as_ptr().add(half * 16)),
                );
            }
        }
    }
}
