use std::fmt;

/// Errors from parsing or validating a GGUF file.
#[derive(Debug)]
pub enum GgufError {
    Io(std::io::Error),
    InvalidMagic,
    UnsupportedVersion(u32),
    UnexpectedEof { offset: usize, needed: usize },
    InvalidUtf8 { offset: usize },
    InvalidValueType(u32),
    InvalidAlignmentPolicy { alignment: usize, reason: &'static str },
    MisalignedTensor { name: String, offset: usize, alignment: usize, required: usize },
    MisalignedDataSection { offset: usize, required: usize },
    UnsupportedTensorType { name: String, type_id: u32 },
    InvalidTensorShape { name: String, reason: String },
    TensorOutOfBounds { name: String, end: usize, file_len: usize },
    OverlappingTensors { first: String, second: String, offset: usize },
    MissingKey(String),
    WrongType { key: String, expected: &'static str },
    InvalidArray { key: String, reason: String },
    NestedTooDeep,
    StringTooLong { offset: usize, len: usize },
    // Split-GGUF validation errors are compiled only with the opt-in feature
    // so default CLI binaries keep their existing size budget.
    #[cfg(feature = "split-gguf")]
    MissingShard { expected: usize, actual: usize },
    #[cfg(feature = "split-gguf")]
    SplitMismatch { reason: String },
    #[cfg(feature = "split-gguf")]
    DuplicateTensorAcrossShards { name: String, first_shard: usize, second_shard: usize },
    #[cfg(feature = "split-gguf")]
    WrongModel { expected: String, actual: String, shard: usize },
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::InvalidMagic => write!(f, "invalid GGUF magic (expected \"GGUF\")"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported GGUF version {v} (only v3 is supported)"),
            Self::UnexpectedEof { offset, needed } => {
                write!(f, "unexpected end of file at offset {offset} (needed {needed} bytes)")
            }
            Self::InvalidUtf8 { offset } => write!(f, "invalid UTF-8 string at offset {offset}"),
            Self::InvalidValueType(t) => write!(f, "invalid GGUF metadata value type {t}"),
            Self::InvalidAlignmentPolicy { alignment, reason } => {
                write!(f, "invalid alignment {alignment}: {reason}")
            }
            Self::MisalignedTensor { name, offset, alignment, required } => write!(
                f,
                "tensor `{name}` at relative offset {offset} is not aligned to {required} bytes (file alignment {alignment})"
            ),
            Self::MisalignedDataSection { offset, required } => write!(
                f,
                "tensor data section at file offset {offset} is not aligned to {required} bytes as required"
            ),
            Self::UnsupportedTensorType { name, type_id } => {
                write!(f, "tensor `{name}` uses unsupported GGML type id {type_id}")
            }
            Self::InvalidTensorShape { name, reason } => {
                write!(f, "invalid shape for tensor `{name}`: {reason}")
            }
            Self::TensorOutOfBounds { name, end, file_len } => write!(
                f,
                "tensor `{name}` extends past end of file (end offset {end}, file length {file_len})"
            ),
            Self::OverlappingTensors { first, second, offset } => write!(
                f,
                "tensors `{first}` and `{second}` overlap at file offset {offset}"
            ),
            Self::MissingKey(k) => write!(f, "missing metadata key `{k}`"),
            Self::WrongType { key, expected } => {
                write!(f, "metadata key `{key}` has the wrong type (expected {expected})")
            }
            Self::InvalidArray { key, reason } => {
                write!(f, "invalid array for metadata key `{key}`: {reason}")
            }
            Self::NestedTooDeep => write!(f, "metadata array nesting is too deep"),
            Self::StringTooLong { offset, len } => {
                write!(f, "string length {len} at offset {offset} exceeds file bounds")
            }
            #[cfg(feature = "split-gguf")]
            Self::MissingShard { expected, actual } => write!(
                f,
                "split GGUF is missing shards: declared {expected}, found {actual}"
            ),
            #[cfg(feature = "split-gguf")]
            Self::SplitMismatch { reason } => write!(f, "invalid split GGUF: {reason}"),
            #[cfg(feature = "split-gguf")]
            Self::DuplicateTensorAcrossShards { name, first_shard, second_shard } => write!(
                f,
                "tensor `{name}` appears in both shard {first_shard} and shard {second_shard}"
            ),
            #[cfg(feature = "split-gguf")]
            Self::WrongModel { expected, actual, shard } => write!(
                f,
                "shard {shard} declares model `{actual}`, expected `{expected}`"
            ),
        }
    }
}

impl std::error::Error for GgufError {}

impl From<std::io::Error> for GgufError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Errors from typed tensor views.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    TypeMismatch { tensor: String, expected: &'static str, actual: &'static str },
    LengthMismatch { tensor: String, bytes: usize, reason: String },
    Alignment { tensor: String, address: usize, required: usize },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TypeMismatch { tensor, expected, actual } => {
                write!(f, "tensor `{tensor}` has type {actual}, expected {expected}")
            }
            Self::LengthMismatch { tensor, bytes, reason } => {
                write!(f, "tensor `{tensor}` ({bytes} bytes) cannot be viewed as requested type: {reason}")
            }
            Self::Alignment { tensor, address, required } => write!(
                f,
                "tensor `{tensor}` data address {address:#x} is not aligned to {required} bytes"
            ),
        }
    }
}

impl std::error::Error for TensorError {}

/// Top-level runtime errors.
#[derive(Debug)]
pub enum CoreError {
    Gguf(GgufError),
    Tensor(TensorError),
    Config(String),
    Kernel(String),
    ContextOverflow { used: usize, requested: usize, capacity: usize },
    InvalidToken { token: u32, vocab: usize },
    Unsupported(String),
    Io(std::io::Error),
    Format(String),
}

impl fmt::Display for CoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(e) => write!(f, "GGUF error: {e}"),
            Self::Tensor(e) => write!(f, "tensor error: {e}"),
            Self::Config(m) => write!(f, "model configuration error: {m}"),
            Self::Kernel(m) => write!(f, "kernel error: {m}"),
            Self::ContextOverflow { used, requested, capacity } => write!(
                f,
                "context overflow: {used} tokens already cached, requested {requested}, capacity {capacity}"
            ),
            Self::InvalidToken { token, vocab } => {
                write!(f, "token id {token} out of range (vocab size {vocab})")
            }
            Self::Unsupported(m) => write!(f, "unsupported: {m}"),
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Format(m) => write!(f, "format error: {m}"),
        }
    }
}

impl std::error::Error for CoreError {}

impl From<GgufError> for CoreError {
    fn from(e: GgufError) -> Self {
        Self::Gguf(e)
    }
}
impl From<TensorError> for CoreError {
    fn from(e: TensorError) -> Self {
        Self::Tensor(e)
    }
}
impl From<std::io::Error> for CoreError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// Fallible calloc-style allocation for `Zeroable` types. Unlike
/// `try_reserve_exact` + `resize`, untouched pages stay lazily backed, so
/// pre-allocated KV/scratch capacity does not inflate peak RSS until used.
pub(crate) fn zeroed_vec<T: bytemuck::Zeroable>(len: usize, what: &str) -> Result<Vec<T>, CoreError> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let layout = std::alloc::Layout::array::<T>(len)
        .map_err(|_| CoreError::Config(format!("{what}: size overflow for {len} elements")))?;
    // SAFETY: layout is non-zero (len > 0 and T is Zeroable, hence not a ZST)
    // and correctly aligned. `alloc_zeroed` gives calloc-style zero pages; the
    // pointer is converted into a Vec with matching length and capacity using
    // the same global allocator.
    let ptr = unsafe { std::alloc::alloc_zeroed(layout) } as *mut T;
    if ptr.is_null() {
        return Err(CoreError::Config(format!("failed to allocate {what} ({len} elements)")));
    }
    Ok(unsafe { Vec::from_raw_parts(ptr, len, len) })
}
