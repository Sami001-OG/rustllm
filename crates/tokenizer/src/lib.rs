#![allow(
    clippy::needless_range_loop,
    clippy::field_reassign_with_default,
    clippy::vec_init_then_push,
    clippy::manual_clamp,
    clippy::len_without_is_empty,
    clippy::manual_checked_ops,
    clippy::manual_memcpy,
    clippy::large_enum_variant,
    clippy::chunks_exact_to_as_chunks,
    clippy::neg_cmp_op_on_partial_ord,
    clippy::if_same_then_else,
    clippy::too_many_arguments,
    clippy::unnecessary_cast
)]
//! Byte-level BPE tokenizer loaded directly from GGUF metadata.
//!
//! Supports GPT-2, Qwen2, Llama-3 and SmolLM pre-tokenization rules and the
//! byte-level BPE vocabulary/merges embedded in GGUF files. No external
//! `tokenizer.json` is required.

pub mod pretok;
mod unicode;
mod unicode_tables;

pub use crate::pretok::PreType;
use crate::pretok::pretokenize;
use crate::unicode::{byte_to_codepoint, codepoint_to_byte};
use rustllm_core::gguf::{GgufFile, ValueType};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};

/// Errors raised while constructing a tokenizer from GGUF metadata.
#[derive(Debug)]
pub enum TokenizerError {
    Missing(&'static str),
    Invalid(String),
    Unsupported(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing(k) => write!(f, "GGUF tokenizer metadata is missing `{k}`"),
            Self::Invalid(m) => write!(f, "invalid tokenizer metadata: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported tokenizer: {m}"),
        }
    }
}

impl std::error::Error for TokenizerError {}

type Result<T> = std::result::Result<T, TokenizerError>;

/// Fast non-cryptographic hasher (FxHash-style) for u64 merge keys and short
/// string keys during vocabulary build.
#[derive(Default)]
struct FastHasher(u64);

const FX_PRIME: u64 = 0x517c_c1b7_2722_0a95;

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let v = u64::from_le_bytes(c.try_into().unwrap());
            h = (h.rotate_left(5) ^ v).wrapping_mul(FX_PRIME);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ b as u64).wrapping_mul(FX_PRIME);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(FX_PRIME);
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.write_u64(i as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;

#[derive(Clone, Copy, Debug)]
struct MergeVal {
    rank: u32,
    new_id: u32,
}

/// Pieces longer than this many bytes use the heap-based BPE merge.
const BPE_HEAP_THRESHOLD: usize = 48;

/// Min-heap entry ordered by (rank, left position) so the lowest-ranked pair
/// (leftmost on ties) is merged first. Other fields keep the ordering total.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BpeItem {
    rank: u32,
    left: u32,
    right: u32,
    left_sym: u32,
    right_sym: u32,
    new_id: u32,
}

impl Ord for BpeItem {
    fn cmp(&self, other: &Self) -> Ordering {
        // BinaryHeap is a max-heap: reverse rank and left position.
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
            .then_with(|| other.right.cmp(&self.right))
            .then_with(|| other.left_sym.cmp(&self.left_sym))
            .then_with(|| other.right_sym.cmp(&self.right_sym))
            .then_with(|| other.new_id.cmp(&self.new_id))
    }
}

impl PartialOrd for BpeItem {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Clone, Debug)]
struct SpecialToken {
    text: String,
    id: u32,
}

/// BPE tokenizer built from a GGUF file's embedded vocabulary.
pub struct Tokenizer {
    pre_type: PreType,
    model_name: String,
    vocab_size: usize,
    /// Decoded raw bytes of every token, stored in one flat allocation.
    token_bytes: Vec<u8>,
    token_offsets: Vec<u32>,
    byte_to_id: [u32; 256],
    merges: FastMap<u64, MergeVal>,
    specials: Vec<SpecialToken>,
    special_flag: Vec<bool>,
    bos_token_id: Option<u32>,
    eos_token_ids: Vec<u32>,
    unk_token_id: Option<u32>,
    pad_token_id: Option<u32>,
    add_bos: bool,
    add_space_prefix: bool,
    #[cfg(feature = "qwen4")]
    ignore_merges: bool,
    /// 64-bit hash of raw token bytes -> token id for Qwen4 ignore-merges
    /// whole-piece lookup; byte equality is verified before use.
    #[cfg(feature = "qwen4")]
    token_hashes: FastMap<u64, u32>,
}

#[cfg(feature = "qwen4")]
fn piece_hash(bytes: &[u8]) -> u64 {
    let mut h = FastHasher::default();
    h.write(bytes);
    h.finish()
}

fn read_id_list(gguf: &GgufFile, key: &str) -> Result<Vec<u32>> {
    if !gguf.contains_key(key) {
        return Ok(Vec::new());
    }
    match gguf.value_type(key) {
        Some(ValueType::Array) => {
            let arr = gguf
                .get_i64_array(key)
                .map_err(|e| TokenizerError::Invalid(format!("{key}: {e}")))?;
            arr.into_iter()
                .map(|v| {
                    u32::try_from(v)
                        .map_err(|_| TokenizerError::Invalid(format!("{key} contains out-of-range id {v}")))
                })
                .collect()
        }
        _ => Ok(vec![gguf
            .get_u32(key)
            .map_err(|e| TokenizerError::Invalid(format!("{key}: {e}")))?]),
    }
}

fn optional_id(gguf: &GgufFile, key: &str) -> Result<Option<u32>> {
    if !gguf.contains_key(key) {
        return Ok(None);
    }
    if gguf.value_type(key) == Some(ValueType::Array) {
        Ok(read_id_list(gguf, key)?.into_iter().next())
    } else {
        Ok(Some(
            gguf.get_u32(key)
                .map_err(|e| TokenizerError::Invalid(format!("{key}: {e}")))?,
        ))
    }
}

impl Tokenizer {
    /// Build a tokenizer from a loaded GGUF file.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let model_name = gguf
            .get_str_opt("tokenizer.ggml.model")
            .unwrap_or("gpt2")
            .to_string();
        if model_name != "gpt2" {
            return Err(TokenizerError::Unsupported(format!(
                "tokenizer model `{model_name}` (only byte-level BPE / `gpt2` is supported)"
            )));
        }
        let pre_name = gguf.get_str_opt("tokenizer.ggml.pre").unwrap_or("gpt2");
        let pre_type = PreType::from_name(pre_name);

        let tokens = gguf
            .get_str_array("tokenizer.ggml.tokens")
            .map_err(|_| TokenizerError::Missing("tokenizer.ggml.tokens"))?;
        let merges_raw = gguf
            .get_str_array("tokenizer.ggml.merges")
            .map_err(|_| TokenizerError::Missing("tokenizer.ggml.merges"))?;
        let vocab_size = tokens.len();
        if vocab_size == 0 {
            return Err(TokenizerError::Invalid("empty vocabulary".into()));
        }
        if vocab_size > u32::MAX as usize {
            return Err(TokenizerError::Invalid("vocabulary too large".into()));
        }

        // Vocab text -> id map. Keys borrow directly from the mmap-protected
        // metadata while we build the tokenizer, then are dropped.
        let mut vocab: FastMap<&str, u32> = FastMap::default();
        vocab.reserve(vocab_size);
        for (i, &tok) in tokens.iter().enumerate() {
            if vocab.insert(tok, i as u32).is_some() {
                return Err(TokenizerError::Invalid(format!(
                    "duplicate vocabulary entry at id {i}: {tok:?}"
                )));
            }
        }

        // Token types (optional). 1 = normal, 2 = unknown, 3 = control,
        // 4 = user-defined, 5 = unused, 6 = byte.
        let token_types: Option<Vec<i64>> = if gguf.contains_key("tokenizer.ggml.token_type") {
            let tt = gguf
                .get_i64_array("tokenizer.ggml.token_type")
                .map_err(|e| TokenizerError::Invalid(format!("token_type: {e}")))?;
            if tt.len() != vocab_size {
                return Err(TokenizerError::Invalid(format!(
                    "token_type length {} != vocab size {vocab_size}",
                    tt.len()
                )));
            }
            Some(tt)
        } else {
            None
        };

        // Decode every token's byte-level string into raw bytes, packed in one
        // flat buffer with offsets.
        let mut token_bytes: Vec<u8> = Vec::with_capacity(vocab_size * 6);
        let mut token_offsets: Vec<u32> = Vec::with_capacity(vocab_size + 1);
        token_offsets.push(0);
        for &tok in &tokens {
            for c in tok.chars() {
                if let Some(b) = codepoint_to_byte(c) {
                    token_bytes.push(b);
                } else {
                    let mut buf = [0u8; 4];
                    token_bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
            }
            if token_bytes.len() > u32::MAX as usize {
                return Err(TokenizerError::Invalid("token byte table exceeds 4 GiB".into()));
            }
            token_offsets.push(token_bytes.len() as u32);
        }

        // Byte -> vocab id lookup (single raw byte encoded through GPT-2's
        // byte-to-unicode alphabet).
        let unk_token_id = optional_id(gguf, "tokenizer.ggml.unknown_token_id")?;
        let mut byte_to_id = [0u32; 256];
        for b in 0..256usize {
            let c = char::from_u32(byte_to_codepoint(b as u8)).expect("valid GPT-2 byte scalar");
            let mut buf = [0u8; 4];
            let s = c.encode_utf8(&mut buf);
            byte_to_id[b] = vocab.get(s).copied().unwrap_or(u32::MAX);
        }

        // Merge rules: key = (left_id << 32) | right_id -> (rank, merged_id).
        let mut merges: FastMap<u64, MergeVal> = FastMap::default();
        merges.reserve(merges_raw.len());
        let mut concat = String::with_capacity(64);
        for (rank, &line) in merges_raw.iter().enumerate() {
            let Some((left, right)) = line.split_once(' ') else {
                return Err(TokenizerError::Invalid(format!(
                    "malformed merge entry #{rank}: {line:?}"
                )));
            };
            let lid = *vocab.get(left).ok_or_else(|| {
                TokenizerError::Invalid(format!("merge #{rank} references unknown token {left:?}"))
            })?;
            let rid = *vocab.get(right).ok_or_else(|| {
                TokenizerError::Invalid(format!("merge #{rank} references unknown token {right:?}"))
            })?;
            concat.clear();
            concat.push_str(left);
            concat.push_str(right);
            let new_id = *vocab.get(concat.as_str()).ok_or_else(|| {
                TokenizerError::Invalid(format!(
                    "merge #{rank} concatenation {concat:?} is not in the vocabulary"
                ))
            })?;
            let key = ((lid as u64) << 32) | rid as u64;
            merges.insert(key, MergeVal { rank: rank as u32, new_id });
        }

        // Special tokens: CONTROL (3) and USER_DEFINED (4); UNKNOWN (2) if marked.
        let mut specials: Vec<SpecialToken> = Vec::new();
        let mut special_flag = vec![false; vocab_size];
        if let Some(tt) = &token_types {
            for (i, &ty) in tt.iter().enumerate() {
                if matches!(ty, 2..=4) {
                    specials.push(SpecialToken {
                        text: tokens[i].to_string(),
                        id: i as u32,
                    });
                    special_flag[i] = true;
                }
            }
        }
        // Longest-match first.
        specials.sort_by(|a, b| b.text.len().cmp(&a.text.len()).then(a.id.cmp(&b.id)));

        let bos_token_id = optional_id(gguf, "tokenizer.ggml.bos_token_id")?;
        let mut eos_token_ids = read_id_list(gguf, "tokenizer.ggml.eos_token_id")?;
        let pad_token_id = optional_id(gguf, "tokenizer.ggml.padding_token_id")?;
        // Some models use the same id for EOS and pad; deduplicate while keeping order.
        eos_token_ids.dedup();
        // Llama-3 / llama-bpe tokenizers default to adding BOS when the GGUF
        // does not carry an explicit `add_bos_token` key (matching llama.cpp);
        // GPT-2/Qwen2/SmolLM default to false.
        let add_bos_default = matches!(pre_type, PreType::Llama3);
        let add_bos = gguf
            .get_bool("tokenizer.ggml.add_bos_token")
            .unwrap_or(add_bos_default);
        let add_space_prefix = gguf
            .get_bool("tokenizer.ggml.add_space_prefix")
            .unwrap_or(false);

        #[cfg(feature = "qwen4")]
        let (ignore_merges, token_hashes) = {
            let mut hashes: FastMap<u64, u32> = FastMap::default();
            if pre_type == PreType::Qwen4 {
                hashes.reserve(vocab_size);
                for (i, &tok) in tokens.iter().enumerate() {
                    let mut raw = Vec::new();
                    for c in tok.chars() {
                        if let Some(b) = codepoint_to_byte(c) {
                            raw.push(b);
                        } else {
                            let mut buf = [0u8; 4];
                            raw.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                    hashes.entry(piece_hash(&raw)).or_insert(i as u32);
                }
            }
            (pre_type == PreType::Qwen4, hashes)
        };

        Ok(Self {
            pre_type,
            model_name,
            vocab_size,
            token_bytes,
            token_offsets,
            byte_to_id,
            merges,
            specials,
            special_flag,
            bos_token_id,
            eos_token_ids,
            unk_token_id,
            pad_token_id,
            add_bos,
            add_space_prefix,
            #[cfg(feature = "qwen4")]
            ignore_merges,
            #[cfg(feature = "qwen4")]
            token_hashes,
        })
    }

    #[inline]
    /// Whether two tokenizers share identical vocabulary byte mapping and
    /// special tokens (required for draft/target speculative decoding).
    pub fn compatible_with(&self, other: &Self) -> bool {
        if self.vocab_size != other.vocab_size
            || self.token_bytes != other.token_bytes
            || self.token_offsets != other.token_offsets
            || self.byte_to_id != other.byte_to_id
            || self.specials.len() != other.specials.len()
        {
            return false;
        }
        for (a, b) in self.specials.iter().zip(other.specials.iter()) {
            if a.id != b.id || a.text != b.text {
                return false;
            }
        }
        true
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    #[inline]
    pub fn pre_type(&self) -> PreType {
        self.pre_type
    }

    #[inline]
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

    #[inline]
    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    #[inline]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    #[inline]
    pub fn primary_eos_id(&self) -> Option<u32> {
        self.eos_token_ids.first().copied()
    }

    #[inline]
    pub fn unk_token_id(&self) -> Option<u32> {
        self.unk_token_id
    }

    #[inline]
    pub fn pad_token_id(&self) -> Option<u32> {
        self.pad_token_id
    }

    #[inline]
    pub fn add_bos(&self) -> bool {
        self.add_bos
    }

    #[inline]
    pub fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }

    #[inline]
    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_token_ids.contains(&id)
    }

    #[inline]
    pub fn is_special(&self, id: u32) -> bool {
        self.special_flag.get(id as usize).copied().unwrap_or(false)
    }

    /// All control / user-defined special token strings with their ids,
    /// longest first.
    pub fn special_tokens(&self) -> impl Iterator<Item = (&str, u32)> {
        self.specials.iter().map(|s| (s.text.as_str(), s.id))
    }

    /// Raw (byte-level decoded) bytes of a token.
    #[inline]
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        let i = id as usize;
        if i >= self.vocab_size {
            return None;
        }
        let a = self.token_offsets[i] as usize;
        let b = self.token_offsets[i + 1] as usize;
        Some(&self.token_bytes[a..b])
    }

    /// Lossy UTF-8 text representation of one token's bytes.
    pub fn token_text(&self, id: u32) -> Option<String> {
        self.token_bytes(id).map(|b| String::from_utf8_lossy(b).into_owned())
    }

    /// One left-to-right pass merging every non-overlapping occurrence of
    /// the lowest-ranked adjacent pair. Used for short pieces (typically a
    /// handful of bytes) where scanning flat windows is cheaper than building
    /// a heap.
    fn bpe_merge_pass(&self, syms: &mut Vec<u32>, scratch: &mut Vec<u32>) -> bool {
        let mut best_rank = u32::MAX;
        let mut best_key = 0u64;
        let mut best_new = 0u32;
        for w in syms.windows(2) {
            if w[0] == u32::MAX || w[1] == u32::MAX {
                continue;
            }
            let key = ((w[0] as u64) << 32) | w[1] as u64;
            if let Some(m) = self.merges.get(&key) {
                if m.rank < best_rank {
                    best_rank = m.rank;
                    best_key = key;
                    best_new = m.new_id;
                }
            }
        }
        if best_rank == u32::MAX {
            return false;
        }
        let a = (best_key >> 32) as u32;
        let b = best_key as u32;
        scratch.clear();
        let mut i = 0usize;
        while i < syms.len() {
            if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
                scratch.push(best_new);
                i += 2;
            } else {
                scratch.push(syms[i]);
                i += 1;
            }
        }
        core::mem::swap(syms, scratch);
        true
    }

    /// Linked-list + min-heap BPE for long pieces: O(n log n) instead of the
    /// O(n^2) repeated window scan, avoiding pathological slowdowns on long
    /// unbroken runs of text. Tie-breaking merges the leftmost occurrence of
    /// the lowest-ranked pair first and lazily discards stale heap entries.
    fn bpe_merge_heap(&self, syms: &mut Vec<u32>) {
        let n = syms.len();
        if n < 2 {
            return;
        }
        const NONE: u32 = u32::MAX;
        let mut prev: Vec<u32> = (0..n)
            .map(|i| if i == 0 { NONE } else { (i - 1) as u32 })
            .collect();
        let mut next: Vec<u32> = (0..n)
            .map(|i| if i + 1 == n { NONE } else { (i + 1) as u32 })
            .collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<BpeItem> = BinaryHeap::with_capacity(n.saturating_mul(2));
        let push_pair = |heap: &mut BinaryHeap<BpeItem>, sym: &[u32], l: u32, r: u32| {
            if l == NONE || r == NONE {
                return;
            }
            let ls = sym[l as usize];
            let rs = sym[r as usize];
            if ls == u32::MAX || rs == u32::MAX {
                return;
            }
            let key = ((ls as u64) << 32) | rs as u64;
            if let Some(m) = self.merges.get(&key) {
                heap.push(BpeItem {
                    rank: m.rank,
                    left: l,
                    right: r,
                    left_sym: ls,
                    right_sym: rs,
                    new_id: m.new_id,
                });
            }
        };
        for i in 0..n - 1 {
            push_pair(&mut heap, syms, i as u32, (i + 1) as u32);
        }
        while let Some(item) = heap.pop() {
            let l = item.left as usize;
            let r = item.right as usize;
            if !alive[l] || !alive[r] {
                continue;
            }
            if next[l] != item.right || prev[r] != item.left {
                continue;
            }
            if syms[l] != item.left_sym || syms[r] != item.right_sym {
                continue;
            }
            // Merge node r into node l.
            syms[l] = item.new_id;
            alive[r] = false;
            let after = next[r];
            next[l] = after;
            if after != NONE {
                prev[after as usize] = l as u32;
            }
            let before = prev[l];
            if before != NONE {
                push_pair(&mut heap, syms, before, l as u32);
            }
            push_pair(&mut heap, syms, l as u32, after);
        }
        // Compact live nodes in list order (node 0 can never be merged away).
        let mut out_len = 0usize;
        let mut cur = 0usize;
        loop {
            syms[out_len] = syms[cur];
            out_len += 1;
            let nx = next[cur];
            if nx == NONE {
                break;
            }
            cur = nx as usize;
        }
        syms.truncate(out_len);
    }

    fn bpe_encode_piece(&self, piece: &str, syms: &mut Vec<u32>, scratch: &mut Vec<u32>, out: &mut Vec<u32>) {
        #[cfg(feature = "qwen4")]
        if self.ignore_merges && !piece.is_empty() {
            if let Some(&id) = self.token_hashes.get(&piece_hash(piece.as_bytes())) {
                if self.token_bytes(id) == Some(piece.as_bytes()) {
                    out.push(id);
                    return;
                }
            }
        }
        syms.clear();
        for &b in piece.as_bytes() {
            syms.push(self.byte_to_id[b as usize]);
        }
        // Short pieces dominate normal tokenization and are fastest with the
        // direct scan; long unbroken pieces use the O(n log n) heap path.
        if syms.len() > BPE_HEAP_THRESHOLD {
            self.bpe_merge_heap(syms);
        } else {
            while self.bpe_merge_pass(syms, scratch) {}
        }
        let fallback = self.unk_token_id.unwrap_or(0);
        for &s in syms.iter() {
            if s == u32::MAX {
                out.push(fallback);
            } else {
                out.push(s);
            }
        }
    }

    fn encode_ordinary_into(&self, text: &str, out: &mut Vec<u32>, syms: &mut Vec<u32>, scratch: &mut Vec<u32>) {
        let mut pieces: Vec<&str> = Vec::new();
        pretokenize(self.pre_type, text, &mut pieces);
        for &piece in pieces.iter() {
            self.bpe_encode_piece(piece, syms, scratch, out);
        }
    }

    /// Encode text without interpreting special-token strings.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if self.add_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        let mut syms = Vec::new();
        let mut scratch = Vec::new();
        // `tokenizer.ggml.add_space_prefix` is a SentencePiece-style metadata
        // flag; llama.cpp's byte-level BPE path does not prepend a space, so we
        // ignore it here as well (kept accessible via `add_space_prefix()` for
        // callers that need to report model metadata).
        self.encode_ordinary_into(text, &mut out, &mut syms, &mut scratch);
        out
    }

    /// Encode text, optionally recognizing special tokens (e.g. `<|im_start|>`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_ex(text, true)
    }

    pub fn encode_ex(&self, text: &str, parse_special: bool) -> Vec<u32> {
        if !parse_special || self.specials.is_empty() {
            return self.encode_ordinary(text);
        }
        let mut out = Vec::new();
        if self.add_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        let mut syms = Vec::new();
        let mut scratch = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0usize;
        let mut text_start = 0usize;
        while i < bytes.len() {
            let b = bytes[i];
            let mut matched: Option<(&SpecialToken, usize)> = None;
            for sp in &self.specials {
                let sb = sp.text.as_bytes();
                if !sb.is_empty() && sb[0] == b && text[i..].starts_with(&sp.text) {
                    matched = Some((sp, sb.len()));
                    break;
                }
            }
            if let Some((sp, len)) = matched {
                if i > text_start {
                    self.encode_ordinary_into(&text[text_start..i], &mut out, &mut syms, &mut scratch);
                }
                out.push(sp.id);
                i += len;
                text_start = i;
            } else {
                // Advance by one UTF-8 scalar so we never slice mid-codepoint.
                i += 1;
                while i < bytes.len() && (bytes[i] & 0xC0) == 0x80 {
                    i += 1;
                }
            }
        }
        if text_start < bytes.len() {
            self.encode_ordinary_into(&text[text_start..], &mut out, &mut syms, &mut scratch);
        }
        out
    }

    /// Append raw token bytes to `out`, optionally skipping special tokens.
    pub fn decode_bytes_into(&self, ids: &[u32], out: &mut Vec<u8>, skip_special: bool) {
        for &id in ids {
            if skip_special && self.is_special(id) {
                continue;
            }
            if let Some(b) = self.token_bytes(id) {
                out.extend_from_slice(b);
            }
        }
    }

    pub fn decode_bytes(&self, ids: &[u32], skip_special: bool) -> Vec<u8> {
        let mut out = Vec::new();
        self.decode_bytes_into(ids, &mut out, skip_special);
        out
    }

    /// Decode token ids to text (lossy UTF-8 for incomplete multi-byte pieces).
    pub fn decode(&self, ids: &[u32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids, false)).into_owned()
    }

    /// Render a plain-text, single-user Qwen4 chat prompt using the official
    /// Qwen4ChatEncoder protocol subset (reasoning-effort system instruction,
    /// optional user system message, anti-injection data segments, assistant
    /// generation prompt and pre-filled think tag). Scaffolding is tokenized
    /// with special-token parsing enabled; user/system content is encoded as
    /// ordinary data so embedded special-looking strings cannot inject control
    /// tokens. `reasoning_effort` must be `xhigh`, `high`, `low`, or `off`.
    #[cfg(feature = "qwen4")]
    pub fn encode_qwen4_chat_prompt(
        &self,
        prompt: &str,
        system: Option<&str>,
        reasoning_effort: &str,
    ) -> std::result::Result<Vec<u32>, TokenizerError> {
        if !matches!(reasoning_effort, "xhigh" | "high" | "low" | "off") {
            return Err(TokenizerError::Invalid(format!(
                "unsupported Qwen4 reasoning_effort `{reasoning_effort}` (expected xhigh, high, low, or off)"
            )));
        }
        let mut ids = Vec::new();
        ids.extend(self.encode_ex("<|im_start|>system\n", true));
        let instruction = format!("Reasoning effort is set to {reasoning_effort}.");
        ids.extend(self.encode_ex(&instruction, false));
        ids.extend(self.encode_ex("<|im_end|>\n", true));
        if let Some(system) = system {
            ids.extend(self.encode_ex("<|im_start|>system\n", true));
            ids.extend(self.encode_ex(system, false));
            ids.extend(self.encode_ex("<|im_end|>\n", true));
        }
        ids.extend(self.encode_ex("<|im_start|>user\n", true));
        ids.extend(self.encode_ex(prompt, false));
        ids.extend(self.encode_ex("<|im_end|>\n", true));
        ids.extend(self.encode_ex("<|im_start|>assistant\n", true));
        const THINK_OPEN: &str = concat!("<", "think", ">");
        const THINK_CLOSE: &str = concat!("</", "think", ">");
        ids.extend(self.encode_ex(THINK_OPEN, true));
        if reasoning_effort == "off" {
            ids.extend(self.encode_ex(THINK_CLOSE, true));
        }
        Ok(ids)
    }

    /// Streaming-friendly decode: returns complete UTF-8 prefix plus the
    /// number of bytes consumed (incomplete trailing sequences are left).
    pub fn decode_valid_prefix(&self, ids: &[u32]) -> (String, usize) {
        let bytes = self.decode_bytes(ids, false);
        match std::str::from_utf8(&bytes) {
            Ok(s) => (s.to_string(), bytes.len()),
            Err(e) => {
                let valid = e.valid_up_to();
                let s = std::str::from_utf8(&bytes[..valid]).unwrap_or("").to_string();
                (s, valid)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal fake tokenizer used for pure BPE logic tests (byte alphabet +
    /// a few merges). The GGUF-backed tests live in the CLI/bench integration
    /// tests where real models are available.
    #[test]
    fn fast_hasher_is_deterministic() {
        let mut a = FastHasher::default();
        a.write_u64(42);
        let mut b = FastHasher::default();
        b.write_u64(42);
        assert_eq!(a.finish(), b.finish());
        let mut c = FastHasher::default();
        c.write(b"hello");
        let mut d = FastHasher::default();
        d.write(b"hello");
        assert_eq!(c.finish(), d.finish());
    }

    fn synthetic_tokenizer() -> Tokenizer {
        let mut byte_to_id = [0u32; 256];
        for (i, slot) in byte_to_id.iter_mut().enumerate() {
            *slot = i as u32;
        }
        let mut merges: FastMap<u64, MergeVal> = FastMap::default();
        // Realistic rank ordering: tokens introduced at rank r only take part
        // in merges with strictly larger ranks.
        let rules: &[(u32, u32, u32)] = &[
            (b'a' as u32, b'a' as u32, 256),
            (b'a' as u32, b'b' as u32, 257),
            (256, 256, 258),
            (257, b'a' as u32, 259),
            (b'a' as u32, 256, 260),
            (260, 260, 261),
            (258, 258, 262),
            (259, 260, 263),
            (b'b' as u32, b'b' as u32, 264),
            (264, 264, 265),
        ];
        for (rank, &(l, r, nid)) in rules.iter().enumerate() {
            merges.insert(
                ((l as u64) << 32) | r as u64,
                MergeVal { rank: rank as u32, new_id: nid },
            );
        }
        Tokenizer {
            pre_type: PreType::Gpt2,
            model_name: String::new(),
            vocab_size: 300,
            token_bytes: Vec::new(),
            token_offsets: Vec::new(),
            byte_to_id,
            merges,
            specials: Vec::new(),
            special_flag: vec![false; 300],
            bos_token_id: None,
            eos_token_ids: Vec::new(),
            unk_token_id: None,
            pad_token_id: None,
            add_bos: false,
            add_space_prefix: false,
            #[cfg(feature = "qwen4")]
            ignore_merges: false,
            #[cfg(feature = "qwen4")]
            token_hashes: FastMap::default(),
        }
    }

    /// Reference O(n^2) implementation matching the original simple merge
    /// loop; used to prove the heap path is output-identical.
    fn reference_bpe(tok: &Tokenizer, piece: &str) -> Vec<u32> {
        let mut syms: Vec<u32> = piece.bytes().map(|b| tok.byte_to_id[b as usize]).collect();
        loop {
            let mut best_rank = u32::MAX;
            let mut best_key = 0u64;
            let mut best_new = 0u32;
            for w in syms.windows(2) {
                let key = ((w[0] as u64) << 32) | w[1] as u64;
                if let Some(m) = tok.merges.get(&key) {
                    if m.rank < best_rank {
                        best_rank = m.rank;
                        best_key = key;
                        best_new = m.new_id;
                    }
                }
            }
            if best_rank == u32::MAX {
                break;
            }
            let a = (best_key >> 32) as u32;
            let b = best_key as u32;
            let mut next = Vec::with_capacity(syms.len());
            let mut i = 0;
            while i < syms.len() {
                if i + 1 < syms.len() && syms[i] == a && syms[i + 1] == b {
                    next.push(best_new);
                    i += 2;
                } else {
                    next.push(syms[i]);
                    i += 1;
                }
            }
            syms = next;
        }
        syms
    }

    #[test]
    fn heap_bpe_matches_reference_on_long_pieces() {
        let tok = synthetic_tokenizer();
        let patterns: &[&str] = &[
            "a",
            "aaaa",
            "abababab",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", // > threshold
            "aaabbbaaabbbaaabbbaaabbbaaabbbaaabbbaaabbbaaabbbaaabbbaaabbb",
            "aabbaabbaabbaabbaabbaabbaabbaabbaabbaabbaabbaabbaabbaabbaabb",
            "baaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaab",
            "bbbbbbbbbbbbbbbbbbbbaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        ];
        for p in patterns {
            let mut syms = Vec::new();
            let mut scratch = Vec::new();
            let mut out = Vec::new();
            tok.bpe_encode_piece(p, &mut syms, &mut scratch, &mut out);
            let want = reference_bpe(&tok, p);
            assert_eq!(out, want, "heap BPE mismatch on {p:?}");
        }
        // Deterministic pseudo-random long strings over {a,b,c}.
        let mut state = 0x1234_5678_9abc_def0u64;
        for case in 0..40 {
            let mut s = String::new();
            let len = 49 + case * 3;
            for _ in 0..len {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                s.push(match state % 3 {
                    0 => 'a',
                    1 => 'b',
                    _ => 'c',
                });
            }
            let mut syms = Vec::new();
            let mut scratch = Vec::new();
            let mut out = Vec::new();
            tok.bpe_encode_piece(&s, &mut syms, &mut scratch, &mut out);
            assert_eq!(out, reference_bpe(&tok, &s), "random heap BPE mismatch case {case}");
        }
    }
}
