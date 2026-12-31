//! Zero-copy GGUF v3 reader built on `memmap2`.
//!
//! Weights are never copied: tensor data is exposed as typed read-only slices
//! borrowing directly from the memory map. The parser validates every offset
//! and length (header, metadata, tensor infos, tensor extents) and enforces
//! the file's declared alignment. A stricter [`AlignmentPolicy::Require64`]
//! mode additionally enforces that the data section and every tensor begin on
//! a 64-byte cache line.

use crate::error::{GgufError, TensorError};
use bytemuck::Pod;
use memmap2::{Mmap, MmapOptions};
use rustllm_kernels::quant::*;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const DEFAULT_ALIGNMENT: usize = 32;
pub const CACHE_LINE: usize = 64;

/// Alignment validation policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AlignmentPolicy {
    /// Standard GGUF rules: data section and tensor offsets must satisfy
    /// `general.alignment` (default 32). Cache-line alignment is measured and
    /// reported through [`GgufFile::is_cacheline_aligned`].
    Gguf,
    /// Additionally require the data section and every tensor offset to be
    /// 64-byte aligned.
    Require64,
}

/// GGUF metadata value types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl ValueType {
    pub fn from_u32(v: u32) -> Result<Self, GgufError> {
        Ok(match v {
            0 => Self::Uint8,
            1 => Self::Int8,
            2 => Self::Uint16,
            3 => Self::Int16,
            4 => Self::Uint32,
            5 => Self::Int32,
            6 => Self::Float32,
            7 => Self::Bool,
            8 => Self::String,
            9 => Self::Array,
            10 => Self::Uint64,
            11 => Self::Int64,
            12 => Self::Float64,
            other => return Err(GgufError::InvalidValueType(other)),
        })
    }

    fn fixed_size(self) -> Option<usize> {
        Some(match self {
            Self::Uint8 | Self::Int8 | Self::Bool => 1,
            Self::Uint16 | Self::Int16 => 2,
            Self::Uint32 | Self::Int32 | Self::Float32 => 4,
            Self::Uint64 | Self::Int64 | Self::Float64 => 8,
            Self::String | Self::Array => return None,
        })
    }
}

#[derive(Clone, Copy, Debug)]
struct RawKv {
    ty: ValueType,
    /// Offset of the value payload (after the key and type tag).
    offset: usize,
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// GGML dimensions, fastest-moving dimension first (`ne[0]` is contiguous).
    pub dims: Vec<u64>,
    pub ty: TensorType,
    pub type_id: u32,
    /// Offset relative to the start of the tensor data section.
    pub rel_offset: usize,
    /// Offset from the start of the mapped file.
    pub abs_offset: usize,
    pub byte_len: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().fold(1usize, |acc, &d| acc.saturating_mul(d as usize))
    }

    pub fn ne0(&self) -> usize {
        self.dims.first().copied().unwrap_or(0) as usize
    }

    pub fn n_rows(&self) -> usize {
        if self.dims.len() >= 2 {
            self.dims[1] as usize
        } else {
            1
        }
    }
}

/// An mmap-backed GGUF v3 file with parsed metadata and zero-copy tensor views.
pub struct GgufFile {
    mmap: Mmap,
    /// Retained read-only FD for Stream-mode `posix_fadvise` range eviction.
    /// `memmap2::Mmap` keeps the mapping alive independently of the FD, but
    /// fadvise needs a live descriptor, so Stream loads keep the original File.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    file: Option<File>,
    version: u32,
    kvs: HashMap<String, RawKv>,
    tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    alignment: usize,
    data_offset: usize,
    cacheline_aligned: bool,
    policy: AlignmentPolicy,
    page_size: usize,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8], pos: usize) -> Self {
        Self { buf, pos }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(GgufError::UnexpectedEof { offset: self.pos, needed: n })?;
        if end > self.buf.len() {
            return Err(GgufError::UnexpectedEof { offset: self.pos, needed: n });
        }
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn skip(&mut self, n: usize) -> Result<(), GgufError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(GgufError::UnexpectedEof { offset: self.pos, needed: n })?;
        if end > self.buf.len() {
            return Err(GgufError::UnexpectedEof { offset: self.pos, needed: n });
        }
        self.pos = end;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.take(1)?[0])
    }
    fn read_i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.read_u8()? as i8)
    }
    fn read_u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn read_i16(&mut self) -> Result<i16, GgufError> {
        Ok(i16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn read_u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_i32(&mut self) -> Result<i32, GgufError> {
        Ok(i32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> Result<i64, GgufError> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn read_f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn read_f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn read_str(&mut self) -> Result<&'a str, GgufError> {
        let off = self.pos;
        let len_u64 = self.read_u64()?;
        let len = usize::try_from(len_u64)
            .map_err(|_| GgufError::StringTooLong { offset: off, len: usize::MAX })?;
        if len > self.remaining() {
            return Err(GgufError::StringTooLong { offset: off, len });
        }
        let start = self.pos;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes).map_err(|_| GgufError::InvalidUtf8 { offset: start })
    }

    fn skip_value(&mut self, ty: ValueType, depth: usize) -> Result<(), GgufError> {
        if depth > 8 {
            return Err(GgufError::NestedTooDeep);
        }
        if let Some(sz) = ty.fixed_size() {
            return self.skip(sz);
        }
        match ty {
            ValueType::String => {
                let off = self.pos;
                let len_u64 = self.read_u64()?;
                let len = usize::try_from(len_u64)
                    .map_err(|_| GgufError::StringTooLong { offset: off, len: usize::MAX })?;
                if len > self.remaining() {
                    return Err(GgufError::StringTooLong { offset: off, len });
                }
                self.skip(len)
            }
            ValueType::Array => {
                let et_raw = self.read_u32()?;
                let et = ValueType::from_u32(et_raw)?;
                let len_u64 = self.read_u64()?;
                let len = usize::try_from(len_u64).map_err(|_| GgufError::UnexpectedEof {
                    offset: self.pos,
                    needed: usize::MAX,
                })?;
                if let Some(sz) = et.fixed_size() {
                    let total = sz.checked_mul(len).ok_or(GgufError::UnexpectedEof {
                        offset: self.pos,
                        needed: usize::MAX,
                    })?;
                    self.skip(total)
                } else {
                    // Strings and nested arrays must be walked element by element
                    // (strings have variable length).
                    for _ in 0..len {
                        self.skip_value(et, depth + 1)?;
                    }
                    Ok(())
                }
            }
            _ => unreachable!(),
        }
    }
}

fn align_up(value: usize, alignment: usize) -> Option<usize> {
    debug_assert!(alignment.is_power_of_two());
    value.checked_add(alignment - 1).map(|v| v & !(alignment - 1))
}

#[inline]
fn align_down(value: usize, alignment: usize) -> usize {
    debug_assert!(alignment.is_power_of_two());
    value & !(alignment - 1)
}

/// OS page size for aligned `madvise` ranges (queried once per mapping).
#[inline]
fn os_page_size() -> usize {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        // SAFETY: `sysconf(_SC_PAGESIZE)` is thread-safe and takes no pointers.
        let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        if v > 0 && (v as usize).is_power_of_two() {
            return v as usize;
        }
    }
    4096
}

fn is_integer_type(ty: ValueType) -> bool {
    matches!(
        ty,
        ValueType::Uint8
            | ValueType::Int8
            | ValueType::Uint16
            | ValueType::Int16
            | ValueType::Uint32
            | ValueType::Int32
            | ValueType::Uint64
            | ValueType::Int64
            | ValueType::Bool
    )
}

fn parse_int_at(mmap: &[u8], kv: RawKv) -> Result<i128, GgufError> {
    let mut r = Reader::new(mmap, kv.offset);
    Ok(match kv.ty {
        ValueType::Uint8 => r.read_u8()? as i128,
        ValueType::Int8 => r.read_i8()? as i128,
        ValueType::Uint16 => r.read_u16()? as i128,
        ValueType::Int16 => r.read_i16()? as i128,
        ValueType::Uint32 => r.read_u32()? as i128,
        ValueType::Int32 => r.read_i32()? as i128,
        ValueType::Uint64 => r.read_u64()? as i128,
        ValueType::Int64 => r.read_i64()? as i128,
        ValueType::Bool => r.read_u8()? as i128,
        _ => {
            return Err(GgufError::InvalidArray {
                key: String::new(),
                reason: "expected integer".into(),
            })
        }
    })
}

impl GgufFile {
    /// Memory-map and validate a GGUF v3 file from disk.
    pub fn open(path: impl AsRef<Path>, policy: AlignmentPolicy) -> Result<Self, GgufError> {
        let file = File::open(path.as_ref())?;
        // SAFETY: read-only mapping of an existing file. As with any mmap, the
        // caller must not mutate/truncate the file while it is mapped. The map
        // is owned by `GgufFile`, so it outlives all tensor views.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        Self::from_mmap(mmap, policy)
    }

    /// Like [`GgufFile::open`] but keeps the read-only file descriptor alive
    /// alongside the mapping so Stream mode can issue range-targeted
    /// `posix_fadvise(POSIX_FADV_DONTNEED)` calls.
    #[cfg(any(target_os = "linux", target_os = "android"))]
    pub(crate) fn open_stream(
        path: impl AsRef<Path>,
        policy: AlignmentPolicy,
    ) -> Result<Self, GgufError> {
        let file = File::open(path.as_ref())?;
        // SAFETY: same read-only mmap contract as `open`.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let mut gguf = Self::from_mmap(mmap, policy)?;
        gguf.file = Some(file);
        Ok(gguf)
    }

    pub fn from_mmap(mmap: Mmap, policy: AlignmentPolicy) -> Result<Self, GgufError> {
        let buf: &[u8] = &mmap;
        let file_len = buf.len();
        if file_len < 4 || buf[0..4] != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic);
        }
        let mut r = Reader::new(buf, 4);
        let version = r.read_u32()?;
        if version != GGUF_VERSION {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = r.read_u64()?;
        let kv_count = r.read_u64()?;
        if tensor_count > 1_000_000 || kv_count > 1_000_000 {
            return Err(GgufError::InvalidTensorShape {
                name: "<header>".into(),
                reason: "unreasonable tensor/metadata count".into(),
            });
        }
        // Each metadata entry is at least 13 bytes (string length + type +
        // smallest value) and each tensor info at least 24 bytes (name length
        // + rank + type + offset). Reject counts that cannot fit in the rest
        // of the file before reserving HashMaps/Vecs for them.
        let remaining = r.remaining() as u64;
        if kv_count > remaining / 13 || tensor_count > remaining / 24 {
            return Err(GgufError::InvalidTensorShape {
                name: "<header>".into(),
                reason: format!(
                    "tensor_count={tensor_count} / kv_count={kv_count} cannot fit in {remaining} remaining bytes"
                ),
            });
        }

        // ---- Metadata key/value pairs -------------------------------------
        let mut kvs: HashMap<String, RawKv> = HashMap::with_capacity(kv_count as usize);
        for _ in 0..kv_count {
            let key = r.read_str()?.to_string();
            let ty = ValueType::from_u32(r.read_u32()?)?;
            let offset = r.pos;
            r.skip_value(ty, 0)?;
            kvs.insert(key, RawKv { ty, offset });
        }

        // Alignment is stored as general.alignment (UINT32, default 32).
        let mut alignment = DEFAULT_ALIGNMENT;
        if let Some(&kv) = kvs.get("general.alignment") {
            let raw = parse_int_at(buf, kv).map_err(|_| GgufError::WrongType {
                key: "general.alignment".into(),
                expected: "integer",
            })?;
            if raw <= 0 || raw > (1 << 20) || !(raw as usize).is_power_of_two() {
                return Err(GgufError::InvalidAlignmentPolicy {
                    alignment: raw.max(0) as usize,
                    reason: "general.alignment must be a power of two in 1..=1MiB",
                });
            }
            alignment = raw as usize;
        }

        // ---- Tensor infos --------------------------------------------------
        struct RawTensor {
            name: String,
            dims: Vec<u64>,
            ty_id: u32,
            rel_offset: usize,
        }
        let mut raw_tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = r.read_str()?.to_string();
            let n_dims = r.read_u32()?;
            if n_dims > 8 {
                return Err(GgufError::InvalidTensorShape {
                    name,
                    reason: format!("unsupported rank {n_dims}"),
                });
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(r.read_u64()?);
            }
            let ty_id = r.read_u32()?;
            let rel_offset_u64 = r.read_u64()?;
            let rel_offset = usize::try_from(rel_offset_u64).map_err(|_| {
                GgufError::InvalidTensorShape {
                    name: name.clone(),
                    reason: "tensor offset does not fit in usize".into(),
                }
            })?;
            raw_tensors.push(RawTensor {
                name,
                dims,
                ty_id,
                rel_offset,
            });
        }
        let header_end = r.pos;
        let data_offset = align_up(header_end, alignment)
            .filter(|&o| o <= file_len)
            .ok_or(GgufError::UnexpectedEof {
                offset: header_end,
                needed: alignment,
            })?;

        if policy == AlignmentPolicy::Require64 && data_offset % CACHE_LINE != 0 {
            return Err(GgufError::MisalignedDataSection {
                offset: data_offset,
                required: CACHE_LINE,
            });
        }

        let mut tensors = Vec::with_capacity(raw_tensors.len());
        let mut tensor_index = HashMap::with_capacity(raw_tensors.len());
        let mut all_offsets_64 = data_offset % CACHE_LINE == 0;
        for rt in raw_tensors {
            let ty = TensorType::from_ggml_id(rt.ty_id);
            let required_rel = if policy == AlignmentPolicy::Require64 {
                CACHE_LINE
            } else {
                alignment
            };
            if rt.rel_offset % required_rel != 0 {
                return Err(GgufError::MisalignedTensor {
                    name: rt.name,
                    offset: rt.rel_offset,
                    alignment,
                    required: required_rel,
                });
            }
            if rt.rel_offset % CACHE_LINE != 0 {
                all_offsets_64 = false;
            }
            let be = ty.block_elems().ok_or_else(|| GgufError::UnsupportedTensorType {
                name: rt.name.clone(),
                type_id: rt.ty_id,
            })?;
            let bb = ty.block_bytes().ok_or_else(|| GgufError::UnsupportedTensorType {
                name: rt.name.clone(),
                type_id: rt.ty_id,
            })?;
            let mut elements: u64 = 1;
            for &d in &rt.dims {
                if d == 0 {
                    return Err(GgufError::InvalidTensorShape {
                        name: rt.name,
                        reason: "zero-sized dimension".into(),
                    });
                }
                elements = elements.checked_mul(d).ok_or_else(|| GgufError::InvalidTensorShape {
                    name: rt.name.clone(),
                    reason: "element count overflow".into(),
                })?;
            }
            let elements_usize = usize::try_from(elements).map_err(|_| GgufError::InvalidTensorShape {
                name: rt.name.clone(),
                reason: "element count does not fit in usize".into(),
            })?;
            if elements_usize % be != 0 {
                return Err(GgufError::InvalidTensorShape {
                    name: rt.name,
                    reason: format!("element count {elements_usize} is not a multiple of block size {be}"),
                });
            }
            let byte_len = (elements_usize / be)
                .checked_mul(bb)
                .ok_or_else(|| GgufError::InvalidTensorShape {
                    name: rt.name.clone(),
                    reason: "byte length overflow".into(),
                })?;
            let abs_offset = data_offset
                .checked_add(rt.rel_offset)
                .ok_or_else(|| GgufError::TensorOutOfBounds {
                    name: rt.name.clone(),
                    end: usize::MAX,
                    file_len,
                })?;
            let end = abs_offset
                .checked_add(byte_len)
                .ok_or_else(|| GgufError::TensorOutOfBounds {
                    name: rt.name.clone(),
                    end: usize::MAX,
                    file_len,
                })?;
            if end > file_len {
                return Err(GgufError::TensorOutOfBounds {
                    name: rt.name,
                    end,
                    file_len,
                });
            }
            let idx = tensors.len();
            if tensor_index.insert(rt.name.clone(), idx).is_some() {
                return Err(GgufError::InvalidTensorShape {
                    name: rt.name,
                    reason: "duplicate tensor name".into(),
                });
            }
            tensors.push(TensorInfo {
                name: rt.name,
                dims: rt.dims,
                ty,
                type_id: rt.ty_id,
                rel_offset: rt.rel_offset,
                abs_offset,
                byte_len,
            });
        }

        // Reject overlapping tensor byte ranges (malformed or malicious files).
        let mut by_offset: Vec<usize> = (0..tensors.len()).collect();
        by_offset.sort_unstable_by_key(|&i| tensors[i].abs_offset);
        for pair in by_offset.windows(2) {
            let a = &tensors[pair[0]];
            let b = &tensors[pair[1]];
            let a_end = a.abs_offset.saturating_add(a.byte_len);
            if a_end > b.abs_offset {
                return Err(GgufError::OverlappingTensors {
                    first: a.name.clone(),
                    second: b.name.clone(),
                    offset: b.abs_offset,
                });
            }
        }

        let cacheline_aligned = all_offsets_64;
        Ok(Self {
            mmap,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            file: None,
            version,
            kvs,
            tensors,
            tensor_index,
            alignment,
            data_offset,
            cacheline_aligned,
            policy,
            page_size: os_page_size(),
        })
    }

    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.mmap
    }

    #[inline]
    pub fn version(&self) -> u32 {
        self.version
    }

    #[inline]
    pub fn alignment(&self) -> usize {
        self.alignment
    }

    #[inline]
    pub fn data_offset(&self) -> usize {
        self.data_offset
    }

    #[inline]
    pub fn policy(&self) -> AlignmentPolicy {
        self.policy
    }

    /// True when the data section and every tensor offset are 64-byte aligned.
    #[inline]
    pub fn is_cacheline_aligned(&self) -> bool {
        self.cacheline_aligned
    }

    /// Base address of the mapping (page aligned).
    #[inline]
    pub fn base_addr(&self) -> usize {
        self.mmap.as_ptr() as usize
    }

    /// OS page size used for aligned mapping advice ranges.
    #[cfg(feature = "moe-page-policy")]
    #[inline]
    pub(crate) fn page_size(&self) -> usize {
        self.page_size
    }

    /// Largest full-page subrange `(mapping_offset, length)` contained inside
    /// `[offset, offset + len)`; partial edge pages are excluded so adjacent
    /// tensor or metadata bytes are never touched.
    pub(crate) fn full_page_subrange(&self, offset: usize, len: usize) -> Option<(usize, usize)> {
        let page = self.page_size;
        let end = offset.checked_add(len)?;
        if end > self.mmap.len() {
            return None;
        }
        let base = self.base_addr();
        let map_end = base.checked_add(self.mmap.len())?;
        let aligned_start = align_up(base.checked_add(offset)?, page)?;
        let aligned_end = align_down(base.checked_add(end)?, page);
        if aligned_end <= aligned_start || aligned_start < base || aligned_end > map_end {
            return None;
        }
        Some((aligned_start - base, aligned_end - aligned_start))
    }

    pub fn tensor_infos(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn tensor_info(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).map(|&i| &self.tensors[i])
    }

    /// Zero-copy typed view of a tensor by name.
    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.tensor_index.get(name).map(|&i| TensorView {
            file: self,
            info: &self.tensors[i],
        })
    }

    pub fn tensors(&self) -> impl Iterator<Item = TensorView<'_>> + '_ {
        self.tensors.iter().map(move |info| TensorView { file: self, info })
    }

    /// Drop resident mapping pages for a pre-aligned, validated range using
    /// `MADV_DONTNEED` (Linux/Android). Only mapping residency is dropped; the
    /// kernel file page cache is not evicted, and any read refaults identical
    /// bytes from the read-only file mapping. No allocation; failures leave
    /// pages resident rather than failing inference.
    #[inline]
    pub(crate) fn advise_discard_aligned(&self, offset: usize, len: usize) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            if len == 0 {
                return;
            }
            let page = self.page_size;
            let Some(end) = offset.checked_add(len) else {
                return;
            };
            if end > self.mmap.len()
                || !offset.is_multiple_of(page)
                || !len.is_multiple_of(page)
            {
                return;
            }
            let Some(addr) = self.base_addr().checked_add(offset) else {
                return;
            };
            if !addr.is_multiple_of(page) {
                return;
            }
            // SAFETY: `addr` is page-aligned, `len` is a positive multiple of
            // the OS page size, and the range lies inside this read-only
            // file-backed mapping. DONTNEED drops clean PTEs; later reads
            // refault identical contents, so immutable slices stay valid.
            unsafe {
                let _ = libc::madvise(addr as *mut libc::c_void, len, libc::MADV_DONTNEED);
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        {
            let _ = (offset, len);
        }
    }

    /// Evict clean file-cache pages for a pre-aligned, validated range of this
    /// model file only via `posix_fadvise(POSIX_FADV_DONTNEED)` (Linux/Android).
    /// No-op when the mapping has no retained FD (non-Stream loads). Never
    /// touches other files or global caches; no allocation.
    #[inline]
    pub(crate) fn advise_file_cache_dontneed(&self, offset: usize, len: usize) {
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            use std::os::unix::io::AsRawFd;
            let Some(file) = self.file.as_ref() else {
                return;
            };
            if len == 0 {
                return;
            }
            let page = self.page_size;
            let Some(end) = offset.checked_add(len) else {
                return;
            };
            if end > self.mmap.len()
                || !offset.is_multiple_of(page)
                || !len.is_multiple_of(page)
            {
                return;
            }
            let (Ok(off), Ok(slen)) = (
                libc::off_t::try_from(offset),
                libc::off_t::try_from(len),
            ) else {
                return;
            };
            // SAFETY: `file` is the open read-only descriptor backing this
            // mapping; the range is page-aligned and wholly inside the file.
            // fadvise returns an error code directly (does not set errno).
            unsafe {
                let _ = libc::posix_fadvise(
                    file.as_raw_fd(),
                    off,
                    slen,
                    libc::POSIX_FADV_DONTNEED,
                );
            }
        }
        #[cfg(not(any(target_os = "linux", target_os = "android")))]
        {
            let _ = (offset, len);
        }
    }

    /// Advise the OS that the pages backing tensor `name` are no longer needed
    /// in the process resident set (`MADV_DONTNEED` on Unix). The mapping is
    /// read-only and file-backed, so later reads refault the original file
    /// contents transparently. Used by the offline packed-weight sidecar path
    /// to avoid holding both raw GGUF pages and packed sidecar pages resident.
    #[cfg(unix)]
    pub fn advise_tensor_dontneed(&self, name: &str) -> Result<(), GgufError> {
        let Some(view) = self.tensor(name) else {
            return Ok(());
        };
        let info = view.info();
        let off = info.abs_offset;
        let len = info.byte_len;
        if len == 0 || off.checked_add(len).is_none_or(|e| e > self.mmap.len()) {
            return Ok(());
        }
        // SAFETY: read-only file-backed mapping; DONTNEED discards resident
        // pages and later accesses repopulate identical contents from the file
        // (Rust memory-model safe for immutable mappings).
        unsafe {
            self.mmap
                .unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, off, len)
        }
        .map_err(GgufError::Io)
    }

    /// Advise the OS that an absolute byte range of the mapping will be read
    /// soon (`MADV_WILLNEED` on Unix), triggering background readahead for
    /// mmap-resident MoE expert weights without copying them into user space.
    #[cfg(unix)]
    pub fn advise_range_willneed(&self, offset: usize, len: usize) -> Result<(), GgufError> {
        if len == 0 {
            return Ok(());
        }
        let end = match offset.checked_add(len) {
            Some(e) if e <= self.mmap.len() => e,
            _ => return Ok(()),
        };
        let _ = end;
        self.mmap
            .advise_range(memmap2::Advice::WillNeed, offset, len)
            .map_err(GgufError::Io)
    }

    #[cfg(not(unix))]
    pub fn advise_range_willneed(&self, _offset: usize, _len: usize) -> Result<(), GgufError> {
        Ok(())
    }

    #[cfg(not(unix))]
    pub fn advise_tensor_dontneed(&self, _name: &str) -> Result<(), GgufError> {
        Ok(())
    }

    // ---- Metadata access ---------------------------------------------------

    pub fn contains_key(&self, key: &str) -> bool {
        self.kvs.contains_key(key)
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.kvs.keys().map(|s| s.as_str())
    }

    pub fn value_type(&self, key: &str) -> Option<ValueType> {
        self.kvs.get(key).map(|kv| kv.ty)
    }

    fn kv(&self, key: &str) -> Result<RawKv, GgufError> {
        self.kvs
            .get(key)
            .copied()
            .ok_or_else(|| GgufError::MissingKey(key.to_string()))
    }

    pub fn get_u64(&self, key: &str) -> Result<u64, GgufError> {
        let kv = self.kv(key)?;
        if !is_integer_type(kv.ty) {
            return Err(GgufError::WrongType { key: key.into(), expected: "integer" });
        }
        let v = parse_int_at(&self.mmap, kv).map_err(|_| GgufError::WrongType {
            key: key.into(),
            expected: "integer",
        })?;
        u64::try_from(v).map_err(|_| GgufError::WrongType { key: key.into(), expected: "unsigned integer" })
    }

    pub fn get_i64(&self, key: &str) -> Result<i64, GgufError> {
        let kv = self.kv(key)?;
        if !is_integer_type(kv.ty) {
            return Err(GgufError::WrongType { key: key.into(), expected: "integer" });
        }
        let v = parse_int_at(&self.mmap, kv).map_err(|_| GgufError::WrongType {
            key: key.into(),
            expected: "integer",
        })?;
        i64::try_from(v).map_err(|_| GgufError::WrongType { key: key.into(), expected: "64-bit integer" })
    }

    pub fn get_u32(&self, key: &str) -> Result<u32, GgufError> {
        let v = self.get_u64(key)?;
        u32::try_from(v).map_err(|_| GgufError::WrongType { key: key.into(), expected: "32-bit unsigned integer" })
    }

    pub fn get_bool(&self, key: &str) -> Result<bool, GgufError> {
        let kv = self.kv(key)?;
        match kv.ty {
            ValueType::Bool | ValueType::Uint8 | ValueType::Int8 => {
                let mut r = Reader::new(&self.mmap, kv.offset);
                Ok(r.read_u8()? != 0)
            }
            _ => Err(GgufError::WrongType { key: key.into(), expected: "bool" }),
        }
    }

    pub fn get_f64(&self, key: &str) -> Result<f64, GgufError> {
        let kv = self.kv(key)?;
        let mut r = Reader::new(&self.mmap, kv.offset);
        match kv.ty {
            ValueType::Float32 => Ok(r.read_f32()? as f64),
            ValueType::Float64 => r.read_f64(),
            ValueType::Uint8 | ValueType::Int8 | ValueType::Uint16 | ValueType::Int16
            | ValueType::Uint32 | ValueType::Int32 | ValueType::Uint64 | ValueType::Int64
            | ValueType::Bool => Ok(parse_int_at(&self.mmap, kv)? as f64),
            _ => Err(GgufError::WrongType { key: key.into(), expected: "float" }),
        }
    }

    pub fn get_f32(&self, key: &str) -> Result<f32, GgufError> {
        Ok(self.get_f64(key)? as f32)
    }

    pub fn get_str(&self, key: &str) -> Result<&str, GgufError> {
        let kv = self.kv(key)?;
        if kv.ty != ValueType::String {
            return Err(GgufError::WrongType { key: key.into(), expected: "string" });
        }
        let mut r = Reader::new(&self.mmap, kv.offset);
        r.read_str()
    }

    pub fn get_str_opt(&self, key: &str) -> Option<&str> {
        if self.kvs.get(key).map(|kv| kv.ty) != Some(ValueType::String) {
            return None;
        }
        self.get_str(key).ok()
    }

    /// Returns `(element_type, length, payload_offset)` for an array KV.
    fn array_header(&self, key: &str) -> Result<(ValueType, usize, usize), GgufError> {
        let kv = self.kv(key)?;
        if kv.ty != ValueType::Array {
            return Err(GgufError::WrongType { key: key.into(), expected: "array" });
        }
        let mut r = Reader::new(&self.mmap, kv.offset);
        let et = ValueType::from_u32(r.read_u32()?)?;
        let len_u64 = r.read_u64()?;
        let len = usize::try_from(len_u64).map_err(|_| GgufError::InvalidArray {
            key: key.into(),
            reason: "array length does not fit in usize".into(),
        })?;
        Ok((et, len, r.pos))
    }

    /// Number of elements in an array metadata value.
    pub fn array_len(&self, key: &str) -> Option<usize> {
        self.array_header(key).ok().map(|(_, len, _)| len)
    }

    /// Borrow a metadata array of strings as zero-copy `&str` slices into the
    /// mmap. The returned `Vec` only holds the slice fat pointers.
    pub fn get_str_array(&self, key: &str) -> Result<Vec<&str>, GgufError> {
        let (et, len, payload) = self.array_header(key)?;
        if et != ValueType::String {
            return Err(GgufError::WrongType { key: key.into(), expected: "string array" });
        }
        let mut r = Reader::new(&self.mmap, payload);
        // Each string occupies at least its 8-byte length prefix; reject
        // absurd array lengths before reserving memory.
        if len > r.remaining() / 8 {
            return Err(GgufError::InvalidArray {
                key: key.into(),
                reason: format!("string array length {len} exceeds remaining payload {} bytes", r.remaining()),
            });
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            out.push(r.read_str()?);
        }
        Ok(out)
    }

    /// Read a metadata array of integers as `i64` values.
    pub fn get_i64_array(&self, key: &str) -> Result<Vec<i64>, GgufError> {
        let (et, len, payload) = self.array_header(key)?;
        let mut r = Reader::new(&self.mmap, payload);
        let min_elem = et.fixed_size().unwrap_or(1);
        if len > r.remaining() / min_elem.max(1) {
            return Err(GgufError::InvalidArray {
                key: key.into(),
                reason: format!("array length {len} exceeds remaining payload {} bytes", r.remaining()),
            });
        }
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            let v: i64 = match et {
                ValueType::Uint8 => r.read_u8()? as i64,
                ValueType::Int8 => r.read_i8()? as i64,
                ValueType::Uint16 => r.read_u16()? as i64,
                ValueType::Int16 => r.read_i16()? as i64,
                ValueType::Uint32 => r.read_u32()? as i64,
                ValueType::Int32 => r.read_i32()? as i64,
                ValueType::Uint64 => {
                    let u = r.read_u64()?;
                    i64::try_from(u).map_err(|_| GgufError::InvalidArray {
                        key: key.into(),
                        reason: "uint64 value exceeds i64".into(),
                    })?
                }
                ValueType::Int64 => r.read_i64()?,
                ValueType::Bool => r.read_u8()? as i64,
                _ => {
                    return Err(GgufError::WrongType {
                        key: key.into(),
                        expected: "integer array",
                    })
                }
            };
            out.push(v);
        }
        Ok(out)
    }

    /// Look up a string-array element by index without materializing the array.
    pub fn get_str_array_elem(&self, key: &str, index: usize) -> Result<&str, GgufError> {
        let (et, len, payload) = self.array_header(key)?;
        if et != ValueType::String {
            return Err(GgufError::WrongType { key: key.into(), expected: "string array" });
        }
        if index >= len {
            return Err(GgufError::InvalidArray {
                key: key.into(),
                reason: format!("index {index} out of range (len {len})"),
            });
        }
        let mut r = Reader::new(&self.mmap, payload);
        for _ in 0..index {
            r.skip_value(ValueType::String, 0)?;
        }
        r.read_str()
    }
}

/// A typed, read-only, zero-copy view over one tensor in a [`GgufFile`].
#[derive(Clone, Copy)]
pub struct TensorView<'a> {
    file: &'a GgufFile,
    info: &'a TensorInfo,
}

impl<'a> TensorView<'a> {
    #[inline]
    pub fn info(&self) -> &'a TensorInfo {
        self.info
    }

    #[inline]
    pub fn name(&self) -> &'a str {
        &self.info.name
    }

    #[inline]
    pub fn ty(&self) -> TensorType {
        self.info.ty
    }

    #[inline]
    pub fn dims(&self) -> &'a [u64] {
        &self.info.dims
    }

    #[inline]
    pub fn ne0(&self) -> usize {
        self.info.ne0()
    }

    #[inline]
    pub fn n_rows(&self) -> usize {
        self.info.n_rows()
    }

    #[inline]
    pub fn n_elements(&self) -> usize {
        self.info.n_elements()
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.info.byte_len
    }

    /// Raw tensor bytes (borrowing the mmap directly).
    #[inline]
    pub fn data(&self) -> &'a [u8] {
        &self.file.mmap[self.info.abs_offset..self.info.abs_offset + self.info.byte_len]
    }

    /// Absolute file offset of the first tensor byte.
    #[inline]
    pub fn file_offset(&self) -> usize {
        self.info.abs_offset
    }

    /// Absolute offset modulo 64 bytes. Zero means cache-line aligned.
    #[inline]
    pub fn address_mod64(&self) -> usize {
        (self.file.base_addr() + self.info.abs_offset) & (CACHE_LINE - 1)
    }

    #[inline]
    pub fn is_cacheline_aligned(&self) -> bool {
        self.address_mod64() == 0
    }

    /// Reinterpret the tensor bytes as a Pod slice, checking alignment and
    /// length. No data is copied.
    pub fn as_slice<T: Pod>(&self) -> Result<&'a [T], TensorError> {
        let data = self.data();
        let size = core::mem::size_of::<T>();
        if size == 0 || !data.len().is_multiple_of(size) {
            return Err(TensorError::LengthMismatch {
                tensor: self.info.name.clone(),
                bytes: data.len(),
                reason: format!("byte length is not a multiple of {}", size),
            });
        }
        let addr = data.as_ptr() as usize;
        if !addr.is_multiple_of(core::mem::align_of::<T>()) {
            return Err(TensorError::Alignment {
                tensor: self.info.name.clone(),
                address: addr,
                required: core::mem::align_of::<T>(),
            });
        }
        bytemuck::try_cast_slice(data).map_err(|e| TensorError::LengthMismatch {
            tensor: self.info.name.clone(),
            bytes: data.len(),
            reason: e.to_string(),
        })
    }

    fn as_blocks<T: Pod>(&self, expected: TensorType) -> Result<&'a [T], TensorError> {
        if self.info.ty != expected {
            return Err(TensorError::TypeMismatch {
                tensor: self.info.name.clone(),
                expected: expected.name(),
                actual: self.info.ty.name(),
            });
        }
        let blocks = self.as_slice::<T>()?;
        let expected_len = self.info.byte_len / core::mem::size_of::<T>();
        if blocks.len() != expected_len {
            return Err(TensorError::LengthMismatch {
                tensor: self.info.name.clone(),
                bytes: self.info.byte_len,
                reason: "block count mismatch".into(),
            });
        }
        Ok(blocks)
    }

    pub fn as_f32(&self) -> Result<&'a [f32], TensorError> {
        if self.info.ty != TensorType::F32 {
            return Err(TensorError::TypeMismatch {
                tensor: self.info.name.clone(),
                expected: "F32",
                actual: self.info.ty.name(),
            });
        }
        self.as_slice::<f32>()
    }

    pub fn as_f16(&self) -> Result<&'a [u16], TensorError> {
        if self.info.ty != TensorType::F16 {
            return Err(TensorError::TypeMismatch {
                tensor: self.info.name.clone(),
                expected: "F16",
                actual: self.info.ty.name(),
            });
        }
        self.as_slice::<u16>()
    }

    pub fn as_q4_0(&self) -> Result<&'a [BlockQ4_0], TensorError> {
        self.as_blocks::<BlockQ4_0>(TensorType::Q4_0)
    }
    pub fn as_q5_0(&self) -> Result<&'a [BlockQ5_0], TensorError> {
        self.as_blocks::<BlockQ5_0>(TensorType::Q5_0)
    }
    pub fn as_q8_0(&self) -> Result<&'a [BlockQ8_0], TensorError> {
        self.as_blocks::<BlockQ8_0>(TensorType::Q8_0)
    }
    pub fn as_q4_k(&self) -> Result<&'a [BlockQ4_K], TensorError> {
        self.as_blocks::<BlockQ4_K>(TensorType::Q4_K)
    }
    pub fn as_q5_k(&self) -> Result<&'a [BlockQ5_K], TensorError> {
        self.as_blocks::<BlockQ5_K>(TensorType::Q5_K)
    }
    pub fn as_q6_k(&self) -> Result<&'a [BlockQ6_K], TensorError> {
        self.as_blocks::<BlockQ6_K>(TensorType::Q6_K)
    }
    pub fn as_q2_k(&self) -> Result<&'a [BlockQ2_K], TensorError> {
        self.as_blocks::<BlockQ2_K>(TensorType::Q2_K)
    }
    pub fn as_q3_k(&self) -> Result<&'a [BlockQ3_K], TensorError> {
        self.as_blocks::<BlockQ3_K>(TensorType::Q3_K)
    }
    pub fn as_iq4_nl(&self) -> Result<&'a [BlockIQ4NL], TensorError> {
        self.as_blocks::<BlockIQ4NL>(TensorType::IQ4_NL)
    }
    pub fn as_iq4_xs(&self) -> Result<&'a [BlockIQ4XS], TensorError> {
        self.as_blocks::<BlockIQ4XS>(TensorType::IQ4_XS)
    }
    pub fn as_tq1_0(&self) -> Result<&'a [BlockTQ1_0], TensorError> {
        self.as_blocks::<BlockTQ1_0>(TensorType::TQ1_0)
    }
    pub fn as_tq2_0(&self) -> Result<&'a [BlockTQ2_0], TensorError> {
        self.as_blocks::<BlockTQ2_0>(TensorType::TQ2_0)
    }
}
