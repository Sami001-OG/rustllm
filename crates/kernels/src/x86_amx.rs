//! Intel AMX int8 prefill GEMM for Q4_K and Q6_K matrices.
//!
//! Rust stdarch does not yet expose stable AMX tile intrinsics, so the tile
//! instructions are emitted through inline assembly. Weights are prepacked at
//! load time into compact 16-output-row tiles in VNNI order: the 4-bit (Q4_K)
//! or 6-bit (Q6_K) quants stay packed in memory, and AVX-512 expands each
//! K-group into a 64-byte-aligned thread-local B tile right before `tileloadd`.
//! That keeps the AMX weight copy close to the raw GGUF size instead of
//! doubling it with pre-expanded int8 values. Q8_K activations are staged into
//! 16-token A tiles once per matmul.
#![cfg(target_arch = "x86_64")]
#![allow(clippy::too_many_arguments, clippy::needless_range_loop)]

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

/// Pre-expanded AMX tile for 16 output rows over one 256-column Q4_K block.
///
/// `qs` stores eight 512-byte groups in VNNI layout (8 K-rows x 16 outputs x
/// 4 K values) as unsigned 4-bit weight values, so each K-group loads directly
/// into a tile register with one `tileloadd`. `scales` is group-major u8,
/// `mins` pairs adjacent super-groups per output column for signed-16 dot
/// accumulation, and `d`/`dmin` keep f16 bits.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Q4AmxBlock {
    pub qs: [u8; 8 * 512],
    pub scales: [u8; 128],
    pub mins: [u8; 128],
    pub d: [u16; 16],
    pub dmin: [u16; 16],
}
unsafe impl bytemuck::Zeroable for Q4AmxBlock {
    fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
unsafe impl bytemuck::Pod for Q4AmxBlock {}

/// Pre-expanded AMX tile for 16 output rows over one 256-column Q6_K block.
///
/// Each of the 16 K-groups carries 256 signed `(q - 32)` bytes in VNNI layout
/// (4 K-rows x 16 outputs x 4 K values), ready for a direct `tileloadd`.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Q6AmxBlock {
    pub qs: [u8; 16 * 256],
    pub scales: [u8; 256],
    pub d: [u16; 16],
    pub pad: [u8; 32],
}
unsafe impl bytemuck::Zeroable for Q6AmxBlock {
    fn zeroed() -> Self {
        unsafe { core::mem::zeroed() }
    }
}
unsafe impl bytemuck::Pod for Q6AmxBlock {}

#[cfg(target_os = "linux")]
fn hugepage_hint_raw(ptr: *const u8, len: usize) {
    if len < (2 << 20) {
        return;
    }
    let start = (ptr as usize) & !4095usize;
    let end = (ptr as usize + len + 4095) & !4095usize;
    let ret: i64;
    unsafe {
        asm!(
            "syscall",
            in("rax") 28i64,
            in("rdi") start as i64,
            in("rsi") (end - start) as i64,
            in("rdx") 14i64,
            lateout("rcx") _,
            lateout("r11") _,
            lateout("rax") ret,
            options(nostack)
        );
    }
    let _ = ret;
}

#[cfg(not(target_os = "linux"))]
fn hugepage_hint_raw(_ptr: *const u8, _len: usize) {}

const _: () = {
    assert!(core::mem::size_of::<TileConfig>() == 64);
    assert!(core::mem::size_of::<Q4AmxBlock>() == 4416);
    assert!(core::mem::size_of::<Q6AmxBlock>() == 4416);
    assert!(core::mem::size_of::<Q4AmxBlock>() == 69 * 64);
    assert!(core::mem::size_of::<Q6AmxBlock>() == 69 * 64);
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
        && is_x86_feature_detected!("avx512vnni")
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
    asm!("ldtilecfg ({})", in(reg) p, options(nostack, readonly, att_syntax));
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
    match tile {
        2 => asm!("tileloadd ({0},{1}), %tmm2", in(reg) ptr, in(reg) stride, options(nostack, readonly, att_syntax)),
        3 => asm!("tileloadd ({0},{1}), %tmm3", in(reg) ptr, in(reg) stride, options(nostack, readonly, att_syntax)),
        _ => unreachable!(),
    }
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

#[inline]
fn q4_nibble(raw: &[u8], col: usize) -> u8 {
    let c = col / 64;
    let rem = col % 64;
    if rem < 32 {
        raw[16 + c * 32 + rem] & 0x0f
    } else {
        raw[16 + c * 32 + rem - 32] >> 4
    }
}

/// Expand a Q4_K tensor into compact AMX-ready tiles. Requires `nrows` multiple of 32.
pub fn pack_q4(data: &[u8], nrows: usize, ncols: usize) -> Result<AmxPacked, String> {
    if nrows == 0 || !nrows.is_multiple_of(32) || ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err("AMX Q4_K needs rows multiple of 32 and cols multiple of 256".into());
    }
    let nb = ncols / QK_K;
    let need = nrows.checked_mul(nb).and_then(|v| v.checked_mul(144)).ok_or("Q4_K size overflow")?;
    if data.len() != need {
        return Err(format!("Q4_K raw length {} != {need}", data.len()));
    }
    // Layout: [32-row group][K block][16-row half], so each gemm task reads a
    // contiguous stream of tile pairs.
    let blocks = (nrows / 32) * nb * 2;
    let chunks = blocks * (core::mem::size_of::<Q4AmxBlock>() / 64);
    let mut storage: Vec<AmxBytes> = Vec::new();
    storage.try_reserve_exact(chunks).map_err(|_| "AMX Q4_K allocation failed".to_string())?;
    hugepage_hint_raw(storage.as_ptr().cast(), chunks * core::mem::size_of::<AmxBytes>());
    storage.resize(chunks, AmxBytes::zeroed());
    let out: &mut [Q4AmxBlock] = unsafe {
        core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<Q4AmxBlock>(), blocks)
    };
    for rg in 0..nrows / 32 {
        for b in 0..nb {
            for half in 0..2 {
                let dst = &mut out[(rg * nb + b) * 2 + half];
                for n in 0..16 {
                    let row = rg * 32 + half * 16 + n;
                    let raw = &data[(row * nb + b) * 144..][..144];
                    dst.d[n] = u16::from_le_bytes([raw[0], raw[1]]);
                    dst.dmin[n] = u16::from_le_bytes([raw[2], raw[3]]);
                    let sc: [u8; K_SCALE_SIZE] = raw[4..16].try_into().unwrap();
                    for s in 0..8 {
                        let (scale, min) = get_scale_min_k4(s, &sc);
                        dst.scales[s * 16 + n] = scale;
                        // Pair adjacent super-groups so the fold can use
                        // signed 16-bit dot products (two groups per i32 lane).
                        dst.mins[(s / 2) * 32 + n * 2 + (s & 1)] = min;
                    }
                    for s in 0..8 {
                        let base = s * 32;
                        for kk in 0..32 {
                            let v = q4_nibble(raw, base + kk);
                            let k4 = kk / 4;
                            let j = kk % 4;
                            dst.qs[s * 512 + (k4 * 16 + n) * 4 + j] = v;
                        }
                    }
                }
            }
        }
    }
    Ok(AmxPacked(storage))
}

#[inline]
fn q6_value(raw: &[u8], col: usize) -> u8 {
    let ql = &raw[0..128];
    let qh = &raw[128..192];
    let h = col / 128;
    let l = col % 128;
    if l < 32 {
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
    }
}

/// Expand a Q6_K tensor into compact AMX-ready tiles. Requires rows multiple of 32.
pub fn pack_q6(data: &[u8], nrows: usize, ncols: usize) -> Result<AmxPacked, String> {
    if nrows == 0 || !nrows.is_multiple_of(32) || ncols == 0 || !ncols.is_multiple_of(QK_K) {
        return Err("AMX Q6_K needs rows multiple of 32 and cols multiple of 256".into());
    }
    let nb = ncols / QK_K;
    let need = nrows.checked_mul(nb).and_then(|v| v.checked_mul(210)).ok_or("Q6_K size overflow")?;
    if data.len() != need {
        return Err(format!("Q6_K raw length {} != {need}", data.len()));
    }
    let blocks = (nrows / 32) * nb * 2;
    let chunks = blocks * (core::mem::size_of::<Q6AmxBlock>() / 64);
    let mut storage: Vec<AmxBytes> = Vec::new();
    storage.try_reserve_exact(chunks).map_err(|_| "AMX Q6_K allocation failed".to_string())?;
    hugepage_hint_raw(storage.as_ptr().cast(), chunks * core::mem::size_of::<AmxBytes>());
    storage.resize(chunks, AmxBytes::zeroed());
    let out: &mut [Q6AmxBlock] = unsafe {
        core::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<Q6AmxBlock>(), blocks)
    };
    for rg in 0..nrows / 32 {
        for b in 0..nb {
            for half in 0..2 {
                let dst = &mut out[(rg * nb + b) * 2 + half];
                for n in 0..16 {
                    let row = rg * 32 + half * 16 + n;
                    let raw = &data[(row * nb + b) * 210..][..210];
                    dst.d[n] = u16::from_le_bytes([raw[208], raw[209]]);
                    for s in 0..16 {
                        dst.scales[s * 16 + n] = raw[192 + s];
                    }
                }
                for s in 0..16 {
                    for n in 0..16 {
                        let row = rg * 32 + half * 16 + n;
                        let raw = &data[(row * nb + b) * 210..][..210];
                        for kk in 0..16 {
                            let v = (q6_value(raw, s * 16 + kk) as i32 - 32) as i8;
                            let k4 = kk / 4;
                            let j = kk % 4;
                            dst.qs[s * 256 + (k4 * 16 + n) * 4 + j] = v as u8;
                        }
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
                        let src = y[row * nb + b].qs.as_ptr().add(s * kb);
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

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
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
    debug_assert!(batch <= 32 && rows.is_multiple_of(32) && nb > 0);
    ensure_tiles(true);
    let blocks: &[Q4AmxBlock] = core::slice::from_raw_parts(
        packed.as_ptr().cast::<Q4AmxBlock>(),
        packed.len() / core::mem::size_of::<Q4AmxBlock>(),
    );
    let ap = a.as_ptr();
    let token_blocks = batch.div_ceil(16);
    let mut cplanes = core::mem::MaybeUninit::<[CPlane; 4]>::uninit();
    let cp = cplanes.as_mut_ptr() as *mut CPlane;
    let mut ac = core::mem::MaybeUninit::<FPlane>::uninit();
    let acp = ac.as_mut_ptr() as *mut f32;
    for rg in 0..rows / 32 {
        let pair_base = rg * nb * 2;
        for b in 0..nb {
            let b0 = &blocks[pair_base + b * 2];
            let b1 = &blocks[pair_base + b * 2 + 1];
            let mut sumi = core::mem::MaybeUninit::<[i32; 64 * 16]>::uninit();
            let sp = sumi.as_mut_ptr() as *mut i32;
            macro_rules! scale_group {
                ($gg:expr) => {{
                    let g_prev: usize = $gg;
                    let first = g_prev == 0;
                    let sc0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        b0.scales.as_ptr().add(g_prev * 16).cast(),
                    ));
                    let sc1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        b1.scales.as_ptr().add(g_prev * 16).cast(),
                    ));
                    for tb in 0..token_blocks {
                        let mlim = (batch - tb * 16).min(16);
                        for half in 0..2 {
                            let sc = if half == 0 { sc0 } else { sc1 };
                            let base_s = (tb * 2 + half) * 16;
                            let plane = cp.add(tb * 2 + half) as *const i32;
                            for m in 0..mlim {
                                let src = _mm512_loadu_si512(plane.add(m * 16).cast());
                                let prod = _mm512_mullo_epi32(src, sc);
                                let dst = sp.add((base_s + m) * 16);
                                if first {
                                    _mm512_storeu_si512(dst.cast(), prod);
                                } else {
                                    let cur = _mm512_loadu_si512(dst.cast());
                                    _mm512_storeu_si512(dst.cast(), _mm512_add_epi32(cur, prod));
                                }
                            }
                        }
                    }
                }};
            }
            for g in 0..8 {
                load_b(0, b0.qs.as_ptr().add(g * 512));
                load_b(1, b1.qs.as_ptr().add(g * 512));
                for tb in 0..token_blocks {
                    let aptr = ap.add(((tb * nb + b) * 8 + g) * 512);
                    if tb == 0 {
                        load_a(2, aptr, 32);
                    } else {
                        load_a(3, aptr, 32);
                    }
                }
                for tb in 0..token_blocks {
                    let (a_tile, c_left, c_right) =
                        if tb == 0 { (2u8, 4u8, 6u8) } else { (3u8, 5u8, 7u8) };
                    zero_tile(c_left);
                    zero_tile(c_right);
                    dpbssd(c_left, a_tile, 0);
                    dpbssd(c_right, a_tile, 1);
                }
                if g > 0 {
                    scale_group!(g - 1);
                }
                for tb in 0..token_blocks {
                    let (p_left, p_right) = if tb == 0 { (4u8, 6u8) } else { (5u8, 7u8) };
                    let l_idx = tb * 2;
                    store_c(p_left, cp.add(l_idx) as *mut i32);
                    store_c(p_right, cp.add(l_idx + 1) as *mut i32);
                }
            }
            scale_group!(7);
            let d0f = _mm512_cvtph_ps(_mm256_loadu_si256(b0.d.as_ptr().cast()));
            let dm0f = _mm512_cvtph_ps(_mm256_loadu_si256(b0.dmin.as_ptr().cast()));
            let d1f = _mm512_cvtph_ps(_mm256_loadu_si256(b1.d.as_ptr().cast()));
            let dm1f = _mm512_cvtph_ps(_mm256_loadu_si256(b1.dmin.as_ptr().cast()));
            for tb in 0..token_blocks {
                let mlim = (batch - tb * 16).min(16);
                for m in 0..mlim {
                    let row = tb * 16 + m;
                    let yb = &*y.as_ptr().add(row * nb + b);
                    let dy = _mm512_set1_ps(yb.d);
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
                    let d0 = _mm512_mul_ps(d0f, dy);
                    let dm0 = _mm512_mul_ps(dm0f, dy);
                    let d1 = _mm512_mul_ps(d1f, dy);
                    let dm1 = _mm512_mul_ps(dm1f, dy);
                    for half in 0..2 {
                        let blk = if half == 0 { b0 } else { b1 };
                        let mut minv = _mm512_setzero_si512();
                        for k in 0..4 {
                            let lo = pair[2 * k] as i16 as u16 as u32;
                            let hi = pair[2 * k + 1] as i16 as u16 as u32;
                            let va = _mm512_set1_epi32((lo | (hi << 16)) as i32);
                            let vb = _mm512_cvtepi8_epi16(_mm256_loadu_si256(
                                blk.mins.as_ptr().add(k * 32).cast(),
                            ));
                            minv = _mm512_dpwssd_epi32(minv, va, vb);
                        }
                        let ti = (tb * 2 + half) * 16 + m;
                        let sv = _mm512_cvtepi32_ps(_mm512_loadu_si512(sp.add(ti * 16).cast()));
                        let mv = _mm512_cvtepi32_ps(minv);
                        let dv = if half == 0 { d0 } else { d1 };
                        let dm = if half == 0 { dm0 } else { dm1 };
                        let dstp = acp.add(row * 32 + half * 16);
                        let mut v = if b == 0 {
                            _mm512_setzero_ps()
                        } else {
                            _mm512_loadu_ps(dstp)
                        };
                        // Match scalar ordering exactly:
                        // sumf += (d * sum as f32) - (dmin * minsum as f32).
                        let svdv = _mm512_mul_ps(sv, dv);
                        let mvdm = _mm512_mul_ps(mv, dm);
                        v = _mm512_add_ps(v, _mm512_sub_ps(svdv, mvdm));
                        _mm512_storeu_ps(dstp, v);
                    }
                }
            }
        }
        for m in 0..batch {
            for half in 0..2 {
                _mm512_storeu_ps(
                    out.add(m * stride + rg * 32 + half * 16),
                    _mm512_loadu_ps(acp.add(m * 32 + half * 16)),
                );
            }
        }
    }
}

#[target_feature(enable = "avx2,fma,avx512f,avx512bw,avx512vnni")]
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
    debug_assert!(batch <= 32 && rows.is_multiple_of(32) && nb > 0);
    ensure_tiles(false);
    let blocks: &[Q6AmxBlock] = core::slice::from_raw_parts(
        packed.as_ptr().cast::<Q6AmxBlock>(),
        packed.len() / core::mem::size_of::<Q6AmxBlock>(),
    );
    let ap = a.as_ptr();
    let token_blocks = batch.div_ceil(16);
    let mut cplanes = core::mem::MaybeUninit::<[CPlane; 4]>::uninit();
    let cp = cplanes.as_mut_ptr() as *mut CPlane;
    let mut ac = core::mem::MaybeUninit::<FPlane>::uninit();
    let acp = ac.as_mut_ptr() as *mut f32;
    for rg in 0..rows / 32 {
        let pair_base = rg * nb * 2;
        for b in 0..nb {
            let b0 = &blocks[pair_base + b * 2];
            let b1 = &blocks[pair_base + b * 2 + 1];
            let mut sumi = core::mem::MaybeUninit::<[i32; 64 * 16]>::uninit();
            let sp = sumi.as_mut_ptr() as *mut i32;
            macro_rules! scale_group {
                ($gg:expr) => {{
                    let g_prev: usize = $gg;
                    let first = g_prev == 0;
                    let sc0 = _mm512_cvtepi8_epi32(_mm_loadu_si128(
                        b0.scales.as_ptr().add(g_prev * 16).cast(),
                    ));
                    let sc1 = _mm512_cvtepi8_epi32(_mm_loadu_si128(
                        b1.scales.as_ptr().add(g_prev * 16).cast(),
                    ));
                    for tb in 0..token_blocks {
                        let mlim = (batch - tb * 16).min(16);
                        for half in 0..2 {
                            let sc = if half == 0 { sc0 } else { sc1 };
                            let base_s = (tb * 2 + half) * 16;
                            let plane = cp.add(tb * 2 + half) as *const i32;
                            for m in 0..mlim {
                                let src = _mm512_loadu_si512(plane.add(m * 16).cast());
                                let prod = _mm512_mullo_epi32(src, sc);
                                let dst = sp.add((base_s + m) * 16);
                                if first {
                                    _mm512_storeu_si512(dst.cast(), prod);
                                } else {
                                    let cur = _mm512_loadu_si512(dst.cast());
                                    _mm512_storeu_si512(dst.cast(), _mm512_add_epi32(cur, prod));
                                }
                            }
                        }
                    }
                }};
            }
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
                for tb in 0..token_blocks {
                    let (a_tile, c_left, c_right) =
                        if tb == 0 { (2u8, 4u8, 6u8) } else { (3u8, 5u8, 7u8) };
                    zero_tile(c_left);
                    zero_tile(c_right);
                    dpbssd(c_left, a_tile, 0);
                    dpbssd(c_right, a_tile, 1);
                }
                if g > 0 {
                    scale_group!(g - 1);
                }
                for tb in 0..token_blocks {
                    let (p_left, p_right) = if tb == 0 { (4u8, 6u8) } else { (5u8, 7u8) };
                    let l_idx = tb * 2;
                    store_c(p_left, cp.add(l_idx) as *mut i32);
                    store_c(p_right, cp.add(l_idx + 1) as *mut i32);
                }
            }
            scale_group!(15);
            let d0f = _mm512_cvtph_ps(_mm256_loadu_si256(b0.d.as_ptr().cast()));
            let d1f = _mm512_cvtph_ps(_mm256_loadu_si256(b1.d.as_ptr().cast()));
            for tb in 0..token_blocks {
                let mlim = (batch - tb * 16).min(16);
                for m in 0..mlim {
                    let row = tb * 16 + m;
                    let dy = _mm512_set1_ps(y[row * nb + b].d);
                    let d0 = _mm512_mul_ps(d0f, dy);
                    let d1 = _mm512_mul_ps(d1f, dy);
                    for half in 0..2 {
                        let ti = (tb * 2 + half) * 16 + m;
                        let sv = _mm512_cvtepi32_ps(_mm512_loadu_si512(sp.add(ti * 16).cast()));
                        let dv = if half == 0 { d0 } else { d1 };
                        let dstp = acp.add(row * 32 + half * 16);
                        let mut v = if b == 0 {
                            _mm512_setzero_ps()
                        } else {
                            _mm512_loadu_ps(dstp)
                        };
                        // Match scalar ordering exactly:
                        // sumf += (f16(d) * y.d) * sum as f32.
                        v = _mm512_add_ps(v, _mm512_mul_ps(sv, dv));
                        _mm512_storeu_ps(dstp, v);
                    }
                }
            }
        }
        for m in 0..batch {
            for half in 0..2 {
                _mm512_storeu_ps(
                    out.add(m * stride + rg * 32 + half * 16),
                    _mm512_loadu_ps(acp.add(m * 32 + half * 16)),
                );
            }
        }
    }
}
