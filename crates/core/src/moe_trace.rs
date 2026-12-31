//! M02 benchmark-only MoE expert-reuse tracing and offline retention
//! simulation (`moe-trace` feature; off by default so the default binary is
//! unchanged).
//!
//! The runtime trace records each **unique routed expert access per layer and
//! forward chunk** with its actual expert byte size, phase (prefill/decode/
//! verify), chunk id, chunk start position, chunk token count and reuse
//! distance (number of unique-expert accesses since the previous access to the
//! same `(layer, expert)`; 0 on first access). Storage is preallocated at
//! engine construction: the measured forward loop performs no allocations.
//!
//! The offline simulator estimates cache misses for whole-layer retention,
//! LRU and frequency-based retention at an identical byte budget using the
//! recorded expert bytes (and caller-provided whole-layer tensor bytes). Its
//! output fields are explicitly `simulated_*` misses; it never labels them
//! disk/storage reads.

use crate::gguf::GgufFile;

/// Default preallocated trace capacity (records). Once full, newer events are
/// counted in `dropped_events` instead of allocating or overwriting history.
pub const MOE_TRACE_CAPACITY: usize = 16_384;

/// Forward phase of a traced MoE chunk.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MoeTracePhase {
    #[default]
    Prefill,
    Decode,
    Verify,
}

/// Metadata shared by all unique-expert records of one forward chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeTraceChunk {
    pub seq: u64,
    pub phase: MoeTracePhase,
    pub start_pos: usize,
    pub tokens: usize,
}

/// One unique routed expert access in a layer/chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeTraceRecord {
    pub layer: u32,
    pub expert: u32,
    /// Actual routed expert byte size (gate + up + down matrices).
    pub bytes: u64,
    pub phase: MoeTracePhase,
    pub chunk_seq: u64,
    pub chunk_start_pos: usize,
    pub chunk_tokens: usize,
    /// Unique-expert access events since the previous access to this
    /// `(layer, expert)`; 0 and `first_access=true` on the first access.
    pub reuse_distance: u64,
    pub first_access: bool,
}

impl Default for MoeTraceRecord {
    fn default() -> Self {
        Self {
            layer: 0,
            expert: 0,
            bytes: 0,
            phase: MoeTracePhase::Prefill,
            chunk_seq: 0,
            chunk_start_pos: 0,
            chunk_tokens: 0,
            reuse_distance: 0,
            first_access: false,
        }
    }
}

/// Preallocated bounded expert-access trace owned by `Scratch`.
pub struct MoeExpertTrace {
    records: Vec<MoeTraceRecord>,
    len: usize,
    dropped: u64,
    access_seq: u64,
    chunk_seq: u64,
    last_seen: Vec<u64>,
    n_experts: usize,
    enabled: bool,
}

impl MoeExpertTrace {
    /// Preallocate trace records and per-(layer, expert) last-access slots.
    pub fn new(n_layers: usize, n_experts: usize, capacity: usize) -> Self {
        assert!(n_layers > 0 && n_experts > 0, "trace dimensions must be positive");
        let slots = n_layers
            .checked_mul(n_experts)
            .expect("MoE trace layer/expert slot overflow");
        Self {
            records: vec![MoeTraceRecord::default(); capacity.max(1)],
            len: 0,
            dropped: 0,
            access_seq: 0,
            chunk_seq: 0,
            last_seen: vec![0u64; slots],
            n_experts,
            enabled: true,
        }
    }

    pub fn capacity(&self) -> usize {
        self.records.len()
    }

    pub fn recorded_len(&self) -> usize {
        self.len
    }

    pub fn total_events(&self) -> u64 {
        self.access_seq
    }

    pub fn dropped_events(&self) -> u64 {
        self.dropped
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Toggle tracing without reallocating; disabled tracing records nothing
    /// and does not advance sequence/reuse counters.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Clear records, sequence counters and last-access slots in place.
    pub fn clear(&mut self) {
        self.len = 0;
        self.dropped = 0;
        self.access_seq = 0;
        self.chunk_seq = 0;
        self.last_seen.fill(0);
    }

    pub fn records(&self) -> &[MoeTraceRecord] {
        &self.records[..self.len]
    }

    /// Start a traced forward chunk. Returns `None` when tracing is disabled.
    pub fn begin_chunk(
        &mut self,
        phase: MoeTracePhase,
        start_pos: usize,
        tokens: usize,
    ) -> Option<MoeTraceChunk> {
        if !self.enabled {
            return None;
        }
        self.chunk_seq = self.chunk_seq.saturating_add(1);
        Some(MoeTraceChunk {
            seq: self.chunk_seq,
            phase,
            start_pos,
            tokens,
        })
    }

    /// Record one unique routed expert access. Bounded: once full, increments
    /// `dropped` while still maintaining sequence/reuse accounting.
    pub fn record_event(&mut self, layer: u32, expert: u32, bytes: u64, chunk: MoeTraceChunk) {
        if !self.enabled {
            return;
        }
        self.access_seq = self.access_seq.saturating_add(1);
        let Some(slot) = (layer as usize)
            .checked_mul(self.n_experts)
            .and_then(|base| base.checked_add(expert as usize))
        else {
            self.dropped = self.dropped.saturating_add(1);
            return;
        };
        if slot >= self.last_seen.len() {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        let prev = self.last_seen[slot];
        let first_access = prev == 0;
        let reuse_distance = if first_access {
            0
        } else {
            self.access_seq.saturating_sub(prev)
        };
        self.last_seen[slot] = self.access_seq;
        if self.len >= self.records.len() {
            self.dropped = self.dropped.saturating_add(1);
            return;
        }
        self.records[self.len] = MoeTraceRecord {
            layer,
            expert,
            bytes,
            phase: chunk.phase,
            chunk_seq: chunk.seq,
            chunk_start_pos: chunk.start_pos,
            chunk_tokens: chunk.tokens,
            reuse_distance,
            first_access,
        };
        self.len += 1;
    }
}

/// Sum actual GGUF tensor payload bytes for each layer (`blk.<layer>.*`).
pub fn layer_weight_bytes(gguf: &GgufFile, n_layers: usize) -> Vec<u64> {
    let mut out = vec![0u64; n_layers];
    for view in gguf.tensors() {
        let Some(rest) = view.name().strip_prefix("blk.") else {
            continue;
        };
        let Some(dot) = rest.find('.') else {
            continue;
        };
        let Ok(layer) = rest[..dot].parse::<usize>() else {
            continue;
        };
        if layer < n_layers {
            out[layer] = out[layer].saturating_add(view.info().byte_len as u64);
        }
    }
    out
}

/// Offline retention policy to compare at an identical byte budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeRetentionPolicy {
    /// Current whole-layer retention: greedily keep whole layers in model order
    /// while their full tensor byte size fits; all expert accesses to a kept
    /// layer are hits, all to a cold layer are misses.
    WholeLayer,
    /// Per-(layer, expert) LRU with byte-capacity eviction.
    Lru,
    /// Per-(layer, expert) LFU with LRU tie-breaking and byte-capacity eviction.
    Frequency,
}

/// Offline simulated cache result. `simulated_misses` counts estimated misses
/// under the model; these are never disk/storage reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeRetentionSimulation {
    pub policy: MoeRetentionPolicy,
    pub budget_bytes: u64,
    pub accesses: u64,
    pub hits: u64,
    pub simulated_misses: u64,
    pub evictions: u64,
    pub cached_entries: usize,
    pub cached_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
struct CacheEntry {
    layer: u32,
    expert: u32,
    bytes: u64,
    last_used: u64,
    freq: u64,
    inserted: u64,
}

/// Simulate whole-layer/LRU/frequency retention at the same `budget_bytes`
/// using recorded unique-expert access bytes and actual `layer_bytes` (usually
/// from [`layer_weight_bytes`]). Pure offline computation; no I/O and no
/// claim about disk reads.
pub fn simulate_moe_retention(
    trace: &[MoeTraceRecord],
    layer_bytes: &[u64],
    policy: MoeRetentionPolicy,
    budget_bytes: u64,
) -> MoeRetentionSimulation {
    let mut hits = 0u64;
    let mut misses = 0u64;
    let mut evictions = 0u64;
    let mut accesses = 0u64;
    match policy {
        MoeRetentionPolicy::WholeLayer => {
            let mut remaining = budget_bytes;
            let mut hot = vec![false; layer_bytes.len()];
            for (i, &bytes) in layer_bytes.iter().enumerate() {
                if bytes <= remaining {
                    hot[i] = true;
                    remaining -= bytes;
                }
            }
            let cached_entries = hot.iter().filter(|&&h| h).count();
            let cached_bytes = layer_bytes
                .iter()
                .zip(hot.iter())
                .filter(|(_, &h)| h)
                .map(|(&b, _)| b)
                .sum();
            for rec in trace {
                accesses += 1;
                let is_hot = hot.get(rec.layer as usize).copied().unwrap_or(false);
                if is_hot {
                    hits += 1;
                } else {
                    misses += 1;
                }
            }
            MoeRetentionSimulation {
                policy,
                budget_bytes,
                accesses,
                hits,
                simulated_misses: misses,
                evictions,
                cached_entries,
                cached_bytes,
            }
        }
        MoeRetentionPolicy::Lru | MoeRetentionPolicy::Frequency => {
            let mut entries: Vec<CacheEntry> = Vec::new();
            let mut current_bytes = 0u64;
            let mut clock = 0u64;
            for rec in trace {
                accesses += 1;
                clock = clock.saturating_add(1);
                if let Some(pos) = entries
                    .iter()
                    .position(|e| e.layer == rec.layer && e.expert == rec.expert)
                {
                    hits += 1;
                    let e = &mut entries[pos];
                    e.last_used = clock;
                    e.freq = e.freq.saturating_add(1);
                    // Touch order is represented by last_used; keep Vec stable
                    // for deterministic iteration.
                    continue;
                }
                misses += 1;
                let need = rec.bytes;
                if need > budget_bytes {
                    continue;
                }
                while current_bytes.saturating_add(need) > budget_bytes && !entries.is_empty() {
                    let victim = match policy {
                        MoeRetentionPolicy::Lru => entries
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, e)| (e.last_used, e.inserted, e.layer, e.expert))
                            .map(|(i, _)| i)
                            .unwrap(),
                        MoeRetentionPolicy::Frequency => entries
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, e)| (e.freq, e.last_used, e.inserted, e.layer, e.expert))
                            .map(|(i, _)| i)
                            .unwrap(),
                        MoeRetentionPolicy::WholeLayer => unreachable!(),
                    };
                    let removed = entries.remove(victim);
                    current_bytes = current_bytes.saturating_sub(removed.bytes);
                    evictions += 1;
                }
                if current_bytes.saturating_add(need) <= budget_bytes {
                    entries.push(CacheEntry {
                        layer: rec.layer,
                        expert: rec.expert,
                        bytes: need,
                        last_used: clock,
                        freq: 1,
                        inserted: clock,
                    });
                    current_bytes = current_bytes.saturating_add(need);
                }
            }
            MoeRetentionSimulation {
                policy,
                budget_bytes,
                accesses,
                hits,
                simulated_misses: misses,
                evictions,
                cached_entries: entries.len(),
                cached_bytes: current_bytes,
            }
        }
    }
}
