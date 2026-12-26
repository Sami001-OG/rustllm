//! Adaptive hot-expert cache for Mixture-of-Experts models.
//!
//! A fixed, pre-allocated slot table owns pinned copies of the hottest
//! (layer, expert) weight triples (gate + up + down). Selected experts are
//! ranked by activation frequency with least-recently-used tie breaking
//! (weighted LFU/LRU); cold experts stream directly from the mmap-backed GGUF
//! weights and are prefetched asynchronously after router top-k selection.
//!
//! Every lookup, copy, update and eviction operates on pre-allocated buffers:
//! zero heap allocations during decode/verification.

use crate::error::CoreError;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeCacheStats {
    pub capacity: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub prefetches: u64,
}

pub struct MoeHotCache {
    capacity: usize,
    slot_stride: usize,
    data: Vec<u8>,
    keys: Vec<u64>,
    freqs: Vec<u32>,
    stamps: Vec<u64>,
    tick: u64,
    hits: u64,
    misses: u64,
    evictions: u64,
    prefetches: u64,
}

impl MoeHotCache {
    /// Allocate `capacity` expert slots, each able to hold up to
    /// `max_expert_bytes` (gate + up + down weight bytes for one expert).
    pub fn try_new(capacity: usize, max_expert_bytes: usize) -> Result<Self, CoreError> {
        let total = capacity
            .checked_mul(max_expert_bytes)
            .ok_or_else(|| CoreError::Config("MoE hot-cache size overflow".into()))?;
        let data = crate::error::zeroed_vec::<u8>(total, "MoE hot-expert cache")?;
        let mut keys = Vec::new();
        keys.try_reserve_exact(capacity)
            .map_err(|_| CoreError::Config(format!("failed to reserve {capacity} MoE cache keys")))?;
        keys.resize(capacity, u64::MAX);
        let mut freqs = Vec::new();
        freqs
            .try_reserve_exact(capacity)
            .map_err(|_| CoreError::Config(format!("failed to reserve {capacity} MoE cache freqs")))?;
        freqs.resize(capacity, 0u32);
        let mut stamps = Vec::new();
        stamps
            .try_reserve_exact(capacity)
            .map_err(|_| CoreError::Config(format!("failed to reserve {capacity} MoE cache stamps")))?;
        stamps.resize(capacity, 0u64);
        Ok(Self {
            capacity,
            slot_stride: max_expert_bytes,
            data,
            keys,
            freqs,
            stamps,
            tick: 0,
            hits: 0,
            misses: 0,
            evictions: 0,
            prefetches: 0,
        })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    #[inline]
    pub fn slot_stride(&self) -> usize {
        self.slot_stride
    }

    /// Bytes pre-allocated for pinned expert copies.
    #[inline]
    pub fn bytes(&self) -> usize {
        self.data.len()
    }

    #[inline]
    fn key(layer: u32, expert: u32) -> u64 {
        ((layer as u64) << 32) | expert as u64
    }

    pub fn contains(&self, layer: u32, expert: u32) -> bool {
        if self.capacity == 0 {
            return false;
        }
        let key = Self::key(layer, expert);
        self.keys.iter().any(|&k| k == key)
    }

    #[inline]
    pub fn note_prefetch(&mut self) {
        self.prefetches = self.prefetches.saturating_add(1);
    }

    /// Look up an expert; on a miss copy its gate/up/down bytes into a pinned
    /// slot (evicting the lowest-frequency, oldest-used slot when full).
    /// Returns the slot index, or `None` when capacity is zero (pure mmap
    /// streaming; the miss is still counted).
    pub fn get_or_insert(
        &mut self,
        layer: u32,
        expert: u32,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
    ) -> Option<usize> {
        let total = gate.len() + up.len() + down.len();
        if total > self.slot_stride {
            self.misses = self.misses.saturating_add(1);
            return None;
        }
        self.tick = self.tick.saturating_add(1);
        if self.capacity == 0 {
            self.misses = self.misses.saturating_add(1);
            return None;
        }
        let key = Self::key(layer, expert);
        if let Some(slot) = self.keys.iter().position(|&k| k == key) {
            self.hits = self.hits.saturating_add(1);
            self.freqs[slot] = self.freqs[slot].saturating_add(1);
            self.stamps[slot] = self.tick;
            return Some(slot);
        }
        self.misses = self.misses.saturating_add(1);
        // Prefer an empty slot; otherwise weighted LFU with LRU tie-break.
        let mut slot = None;
        for i in 0..self.capacity {
            if self.keys[i] == u64::MAX {
                slot = Some(i);
                break;
            }
        }
        let slot = match slot {
            Some(s) => s,
            None => {
                let mut best = 0usize;
                let mut best_freq = self.freqs[0];
                let mut best_stamp = self.stamps[0];
                for i in 1..self.capacity {
                    let f = self.freqs[i];
                    let st = self.stamps[i];
                    if f < best_freq || (f == best_freq && st < best_stamp) {
                        best = i;
                        best_freq = f;
                        best_stamp = st;
                    }
                }
                self.evictions = self.evictions.saturating_add(1);
                best
            }
        };
        let base = slot * self.slot_stride;
        self.data[base..base + gate.len()].copy_from_slice(gate);
        let o = base + gate.len();
        self.data[o..o + up.len()].copy_from_slice(up);
        let o = o + up.len();
        self.data[o..o + down.len()].copy_from_slice(down);
        self.keys[slot] = key;
        self.freqs[slot] = 1;
        self.stamps[slot] = self.tick;
        let base = slot * self.slot_stride;
        debug_assert!(base + total <= self.data.len());
        Some(slot)
    }

    #[inline]
    pub fn slot_slice(&self, slot: usize, offset: usize, len: usize) -> &[u8] {
        let base = slot * self.slot_stride + offset;
        &self.data[base..base + len]
    }

    pub fn stats(&self) -> MoeCacheStats {
        MoeCacheStats {
            capacity: self.capacity,
            hits: self.hits,
            misses: self.misses,
            evictions: self.evictions,
            prefetches: self.prefetches,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfu_lru_eviction_and_zero_capacity_streaming() {
        let mut cache = MoeHotCache::try_new(2, 6).unwrap();
        // Expert A=1: [1,1,1] x 3 parts; B, C.
        let a = cache.get_or_insert(0, 1, &[1, 1], &[1], &[1, 1, 1]);
        assert_eq!(a, Some(0));
        let b = cache.get_or_insert(0, 2, &[2, 2], &[2], &[2, 2, 2]);
        assert_eq!(b, Some(1));
        // Touch A -> freq 2; B stays freq 1.
        assert_eq!(cache.get_or_insert(0, 1, &[1, 1], &[1], &[1, 1, 1]), Some(0));
        // C evicts B (lower frequency).
        let c = cache.get_or_insert(0, 3, &[3, 3], &[3], &[3, 3, 3]);
        assert_eq!(c, Some(1));
        assert!(cache.contains(0, 1));
        assert!(!cache.contains(0, 2));
        assert!(cache.contains(0, 3));
        let st = cache.stats();
        assert_eq!((st.hits, st.misses, st.evictions), (1, 3, 1));
        assert_eq!(cache.slot_slice(0, 0, 2), &[1u8, 1]);
        assert_eq!(cache.slot_slice(1, 3, 3), &[3u8, 3, 3]);

        let mut zero = MoeHotCache::try_new(0, 6).unwrap();
        assert_eq!(zero.get_or_insert(0, 1, &[1], &[1], &[1]), None);
        assert_eq!(zero.stats().misses, 1);
    }
}
