//! Read-only split-GGUF access (Q04, opt-in feature `split-gguf`).
//!
//! Each shard is memory-mapped once through [`GgufFile`]. Tensor names are
//! resolved to a `(shard, local byte range)` without concatenating or copying
//! any tensor data. Views borrow the owning [`SplitGguf`], so mappings stay
//! alive for the lifetime of every returned [`SplitTensorView`].
//!
//! Validation performed here:
//! * shard count matches `split.count` and `split.no` covers `0..count-1`
//!   in order;
//! * `split.tensors.count` is consistent across shards and equals the sum of
//!   inspected tensors;
//! * tensor names are globally unique across shards (per-shard duplicates,
//!   offsets, alignment, bounds and overlaps are already rejected by
//!   [`GgufFile::open`]);
//! * `general.architecture` and `general.name` where present are consistent
//!   across shards, rejecting overtly mixed/wrong-model shard sets;
//! * every resolved local range is checked for overflow and stays inside the
//!   owning shard.
//!
//! Single-file behavior is preserved: a one-file open without split metadata
//! behaves like [`GgufFile`], and a single-file GGUF containing `split.count=1`
//! is accepted after checking `split.no=0` and `split.tensors.count`.

use crate::error::GgufError;
use crate::gguf::{AlignmentPolicy, GgufFile, TensorInfo, TensorView};
use std::collections::HashMap;
use std::ops::Deref;
use std::path::{Path, PathBuf};

/// Location of a tensor inside one shard, without any concatenated offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitTensorLocation {
    /// Zero-based shard index in the validated split order.
    pub shard: usize,
    /// Byte offset from the start of the owning shard file.
    pub offset: usize,
    /// Byte length of the tensor in that shard.
    pub len: usize,
    /// Offset relative to the owning shard's GGUF data section.
    pub rel_offset: usize,
}

/// A zero-copy tensor view whose storage lives in one shard mapping.
///
/// `Deref<Target = TensorView<'a>>` exposes the same metadata/typed-view API
/// as single-file tensors (`name`, `data`, `as_f32`, `as_q4_k`, ...), with all
/// offsets and addresses relative to the owning shard only.
#[derive(Clone, Copy)]
pub struct SplitTensorView<'a> {
    shard: usize,
    view: TensorView<'a>,
}

impl<'a> SplitTensorView<'a> {
    #[inline]
    pub fn shard_index(&self) -> usize {
        self.shard
    }

    #[inline]
    pub fn info(&self) -> &'a TensorInfo {
        self.view.info()
    }

    #[inline]
    pub fn location(&self) -> SplitTensorLocation {
        let info = self.view.info();
        SplitTensorLocation {
            shard: self.shard,
            offset: info.abs_offset,
            len: info.byte_len,
            rel_offset: info.rel_offset,
        }
    }

    #[inline]
    pub fn local_view(&self) -> TensorView<'a> {
        self.view
    }
}

impl<'a> Deref for SplitTensorView<'a> {
    type Target = TensorView<'a>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.view
    }
}

/// A validated read-only collection of one or more GGUF shards.
pub struct SplitGguf {
    shards: Vec<GgufFile>,
    locations: HashMap<String, SplitTensorLocation>,
    split_declared: bool,
}

impl SplitGguf {
    /// Open explicit shard paths in split order (`split.no` 0, 1, ...).
    ///
    /// A single path opens normal single-file GGUFs unchanged. Corrupt,
    /// truncated, missing or inconsistent shards return a [`GgufError`]
    /// without panicking.
    pub fn open<P: AsRef<Path>>(paths: &[P], policy: AlignmentPolicy) -> Result<Self, GgufError> {
        if paths.is_empty() {
            return Err(GgufError::MissingShard {
                expected: 1,
                actual: 0,
            });
        }
        let mut shards = Vec::with_capacity(paths.len());
        for path in paths {
            shards.push(GgufFile::open(path, policy)?);
        }
        Self::from_shards(shards)
    }

    /// Open a single-file GGUF, or discover all siblings from a split filename
    /// of the form `PREFIX-00001-of-0000N.gguf` (all files `00001..=N` must
    /// exist). Missing siblings return [`GgufError::MissingShard`].
    pub fn open_first(path: impl AsRef<Path>, policy: AlignmentPolicy) -> Result<Self, GgufError> {
        let path = path.as_ref();
        if let Some(paths) = sibling_shard_paths(path) {
            let found = paths.iter().filter(|p| p.is_file()).count();
            if found != paths.len() {
                return Err(GgufError::MissingShard {
                    expected: paths.len(),
                    actual: found,
                });
            }
            return Self::open(&paths, policy);
        }
        Self::open(&[path], policy)
    }

    fn from_shards(shards: Vec<GgufFile>) -> Result<Self, GgufError> {
        let n = shards.len();
        let mut split_nos = Vec::with_capacity(n);
        let mut split_counts = Vec::with_capacity(n);
        let mut split_tensors = Vec::with_capacity(n);
        let mut any_split = false;
        for shard in &shards {
            let no = optional_u64(shard, "split.no")?;
            let count = optional_u64(shard, "split.count")?;
            let tensors = optional_u64(shard, "split.tensors.count")?;
            any_split |= no.is_some() || count.is_some() || tensors.is_some();
            split_nos.push(no);
            split_counts.push(count);
            split_tensors.push(tensors);
        }

        if any_split {
            for i in 0..n {
                if split_nos[i].is_none()
                    || split_counts[i].is_none()
                    || split_tensors[i].is_none()
                {
                    return Err(GgufError::SplitMismatch {
                        reason: format!(
                            "shard {i} is missing one of split.no, split.count, split.tensors.count"
                        ),
                    });
                }
            }
            let first_count = split_counts[0].unwrap_or(0);
            if split_counts.iter().any(|c| *c != Some(first_count)) {
                return Err(GgufError::SplitMismatch {
                    reason: format!("inconsistent split.count values: {split_counts:?}"),
                });
            }
            let declared = usize::try_from(first_count).map_err(|_| GgufError::SplitMismatch {
                reason: format!("split.count {first_count} does not fit in usize"),
            })?;
            if declared != n {
                return Err(if n < declared {
                    GgufError::MissingShard {
                        expected: declared,
                        actual: n,
                    }
                } else {
                    GgufError::SplitMismatch {
                        reason: format!("split.count is {declared}, but {n} shards were provided"),
                    }
                });
            }
            for (i, no) in split_nos.iter().enumerate() {
                if *no != Some(i as u64) {
                    return Err(GgufError::SplitMismatch {
                        reason: format!("shard {i} has split.no {no:?}, expected {i}"),
                    });
                }
            }
            let declared_tensors = split_tensors[0].unwrap_or(0);
            if split_tensors.iter().any(|c| *c != Some(declared_tensors)) {
                return Err(GgufError::SplitMismatch {
                    reason: format!(
                        "inconsistent split.tensors.count values: {split_tensors:?}"
                    ),
                });
            }
            let mut inspected: u64 = 0;
            for shard in &shards {
                inspected = inspected
                    .checked_add(shard.tensor_infos().len() as u64)
                    .ok_or_else(|| GgufError::SplitMismatch {
                        reason: "total tensor count overflow".into(),
                    })?;
            }
            if inspected != declared_tensors {
                return Err(GgufError::SplitMismatch {
                    reason: format!(
                        "split.tensors.count is {declared_tensors}, but inspected shards contain {inspected} tensors"
                    ),
                });
            }
        } else if n > 1 {
            return Err(GgufError::SplitMismatch {
                reason: "multiple shards provided without split.no/split.count/split.tensors.count".into(),
            });
        }

        // Model identity: shard 0 usually carries the full metadata block and
        // later shards may carry only split keys. Any identity key that is
        // present in a later shard must agree with shard 0.
        validate_consistent_str(&shards, "general.architecture", true)?;
        validate_consistent_str(&shards, "general.name", false)?;

        let mut locations: HashMap<String, SplitTensorLocation> =
            HashMap::with_capacity(shards.iter().map(|s| s.tensor_infos().len()).sum());
        for (shard_idx, shard) in shards.iter().enumerate() {
            let file_len = shard.bytes().len();
            for info in shard.tensor_infos() {
                let loc = SplitTensorLocation {
                    shard: shard_idx,
                    offset: info.abs_offset,
                    len: info.byte_len,
                    rel_offset: info.rel_offset,
                };
                let end = loc.offset.checked_add(loc.len).ok_or_else(|| {
                    GgufError::TensorOutOfBounds {
                        name: info.name.clone(),
                        end: usize::MAX,
                        file_len,
                    }
                })?;
                if end > file_len {
                    return Err(GgufError::TensorOutOfBounds {
                        name: info.name.clone(),
                        end,
                        file_len,
                    });
                }
                if let Some(first) = locations.insert(info.name.clone(), loc) {
                    return Err(GgufError::DuplicateTensorAcrossShards {
                        name: info.name.clone(),
                        first_shard: first.shard,
                        second_shard: shard_idx,
                    });
                }
            }
        }

        Ok(Self {
            shards,
            locations,
            split_declared: any_split,
        })
    }

    #[inline]
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    #[inline]
    pub fn is_split(&self) -> bool {
        self.split_declared
    }

    #[inline]
    pub fn shard(&self, index: usize) -> Option<&GgufFile> {
        self.shards.get(index)
    }

    #[inline]
    pub fn shards(&self) -> &[GgufFile] {
        &self.shards
    }

    /// Shard owning the primary metadata block in standard GGUF splits.
    #[inline]
    pub fn primary(&self) -> &GgufFile {
        &self.shards[0]
    }

    #[inline]
    pub fn tensor_count(&self) -> usize {
        self.locations.len()
    }

    #[inline]
    pub fn tensor_location(&self, name: &str) -> Option<SplitTensorLocation> {
        self.locations.get(name).copied()
    }

    /// Zero-copy tensor view resolved through the global name index; the data
    /// slice borrows only the owning shard mapping.
    pub fn tensor(&self, name: &str) -> Option<SplitTensorView<'_>> {
        let loc = self.locations.get(name)?;
        let view = self.shards[loc.shard].tensor(name)?;
        Some(SplitTensorView {
            shard: loc.shard,
            view,
        })
    }

    /// Iterate tensors in shard order, then tensor-info order within a shard.
    pub fn tensors(&self) -> impl Iterator<Item = SplitTensorView<'_>> + '_ {
        self.shards.iter().enumerate().flat_map(|(shard, file)| {
            file.tensors()
                .map(move |view| SplitTensorView { shard, view })
        })
    }

    /// Drop mapping pages only for the shard that owns `name`.
    pub fn advise_tensor_dontneed(&self, name: &str) -> Result<(), GgufError> {
        match self.locations.get(name) {
            Some(loc) => self.shards[loc.shard].advise_tensor_dontneed(name),
            None => Ok(()),
        }
    }

    /// Read-ahead only for the shard that owns `name`, using that shard's local
    /// byte offset.
    pub fn advise_tensor_willneed(&self, name: &str) -> Result<(), GgufError> {
        match self.locations.get(name) {
            Some(loc) => self.shards[loc.shard].advise_range_willneed(loc.offset, loc.len),
            None => Ok(()),
        }
    }

    /// Read-ahead an explicit local range on one shard. Out-of-range shard
    /// indexes and byte ranges are ignored, matching single-file hint behavior.
    pub fn advise_shard_range_willneed(
        &self,
        shard: usize,
        offset: usize,
        len: usize,
    ) -> Result<(), GgufError> {
        match self.shards.get(shard) {
            Some(file) => file.advise_range_willneed(offset, len),
            None => Ok(()),
        }
    }
}

fn optional_u64(shard: &GgufFile, key: &str) -> Result<Option<u64>, GgufError> {
    match shard.get_u64(key) {
        Ok(value) => Ok(Some(value)),
        Err(GgufError::MissingKey(_)) => Ok(None),
        Err(err) => Err(err),
    }
}

fn validate_consistent_str(
    shards: &[GgufFile],
    key: &str,
    require_for_split: bool,
) -> Result<(), GgufError> {
    let mut expected: Option<String> = None;
    for (i, shard) in shards.iter().enumerate() {
        let value = match shard.get_str(key) {
            Ok(v) => Some(v.to_string()),
            Err(GgufError::MissingKey(_)) => None,
            Err(err) => return Err(err),
        };
        let Some(value) = value else { continue };
        if value.is_empty() {
            return Err(GgufError::SplitMismatch {
                reason: format!("shard {i} has empty {key}"),
            });
        }
        match &expected {
            None => expected = Some(value),
            Some(prev) if prev == &value => {}
            Some(prev) => {
                if key == "general.architecture" {
                    return Err(GgufError::WrongModel {
                        expected: prev.clone(),
                        actual: value,
                        shard: i,
                    });
                }
                return Err(GgufError::SplitMismatch {
                    reason: format!(
                        "shard {i} has {key} `{value}`, expected `{prev}`"
                    ),
                });
            }
        }
    }
    if require_for_split && shards.len() > 1 && expected.is_none() {
        return Err(GgufError::SplitMismatch {
            reason: format!("no shard declares {key}; cannot validate model identity"),
        });
    }
    Ok(())
}

/// Parse the standard llama.cpp/ggml split filename suffix
/// `PREFIX-00001-of-0000N.gguf`. Returns all sibling paths in split order.
fn sibling_shard_paths(path: &Path) -> Option<Vec<PathBuf>> {
    let name = path.file_name()?.to_str()?;
    let stem = name.strip_suffix(".gguf")?;
    let marker = "-of-";
    let marker_pos = stem.rfind(marker)?;
    let total_str = &stem[marker_pos + marker.len()..];
    let before = &stem[..marker_pos];
    let dash = before.rfind('-')?;
    let no_str = &before[dash + 1..];
    let prefix = &before[..dash];
    if no_str.len() != 5
        || total_str.len() != 5
        || !no_str.bytes().all(|b| b.is_ascii_digit())
        || !total_str.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let total: usize = total_str.parse().ok()?;
    if total == 0 || total > 99_999 {
        return None;
    }
    let mut paths = Vec::with_capacity(total);
    for i in 1..=total {
        let file = format!("{prefix}-{i:05}-of-{total:05}.gguf");
        paths.push(path.with_file_name(file));
    }
    Some(paths)
}
