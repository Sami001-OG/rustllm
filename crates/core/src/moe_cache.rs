//! Adaptive hot-expert cache for Mixture-of-Experts models.
//!
//! A fixed, pre-allocated slot table owns pinned copies of the hottest
//! (layer, expert) weight triples (gate + up + down). Selected experts are
//! ranked by activation frequency with least-recently-used tie breaking
//! (weighted LFU/LRU). Empty slots are filled eagerly; once the cache is full,
//! a direct-mapped second-touch admission filter promotes only experts that
//! miss at least twice before evicting a resident slot. This avoids copying
//! cold one-off experts into the cache during large-MoE decode (where the
//! per-token working set routinely exceeds the cache capacity).
//!
//! Cold experts stream directly from the mmap-backed GGUF weights and are
//! prefetched asynchronously after router top-k selection. Every lookup,
//! admission decision, copy, update and eviction operates on pre-allocated
//! buffers: zero heap allocations during decode/verification.

use crate::error::CoreError;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeCacheStats {
    pub capacity: usize,
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub prefetches: u64,
}

/// Result of probing the hot-expert cache for one `(layer, expert)` pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheAccess {
    /// Resident in `slot`; the caller can read the pinned bytes.
    Hit(usize),
    /// Not resident. The caller computes from the mmap source slice and, when
    /// `admit` is true, calls [`MoeHotCache::insert`] afterwards to pin it.
    Miss { admit: bool },
}

#[inline]
fn hash_key(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub struct MoeHotCache {
    capacity: usize,
    slot_stride: usize,
    data: Vec<u8>,
    keys: Vec<u64>,
    freqs: Vec<u32>,
    stamps: Vec<u64>,
    /// Direct-mapped admission filter (empty when capacity == 0).
    cand_keys: Vec<u64>,
    cand_counts: Vec<u8>,
    cand_stamps: Vec<u64>,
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
        let cand_len = if capacity == 0 {
            0
        } else {
            capacity
                .saturating_mul(4)
                .next_power_of_two()
                .max(16)
                .min(1 << 16)
        };
        let mut cand_keys = Vec::new();
        cand_keys
            .try_reserve_exact(cand_len)
            .map_err(|_| CoreError::Config("failed to reserve MoE admission table".into()))?;
        cand_keys.resize(cand_len, u64::MAX);
        let mut cand_counts = Vec::new();
        cand_counts
            .try_reserve_exact(cand_len)
            .map_err(|_| CoreError::Config("failed to reserve MoE admission counts".into()))?;
        cand_counts.resize(cand_len, 0u8);
        let mut cand_stamps = Vec::new();
        cand_stamps
            .try_reserve_exact(cand_len)
            .map_err(|_| CoreError::Config("failed to reserve MoE admission stamps".into()))?;
        cand_stamps.resize(cand_len, 0u64);
        Ok(Self {
            capacity,
            slot_stride: max_expert_bytes,
            data,
            keys,
            freqs,
            stamps,
            cand_keys,
            cand_counts,
            cand_stamps,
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

    /// Probe the cache for `(layer, expert)`, updating LRU/LFU statistics and
    /// (when full) the second-touch admission filter. No weight bytes are
    /// copied here.
    pub fn access(&mut self, layer: u32, expert: u32) -> CacheAccess {
        self.tick = self.tick.saturating_add(1);
        let key = Self::key(layer, expert);
        if self.capacity == 0 {
            self.misses = self.misses.saturating_add(1);
            return CacheAccess::Miss { admit: false };
        }
        if let Some(slot) = self.keys.iter().position(|&k| k == key) {
            self.hits = self.hits.saturating_add(1);
            self.freqs[slot] = self.freqs[slot].saturating_add(1);
            self.stamps[slot] = self.tick;
            return CacheAccess::Hit(slot);
        }
        self.misses = self.misses.saturating_add(1);
        if self.keys.iter().any(|&k| k == u64::MAX) {
            // Warm up free slots eagerly.
            return CacheAccess::Miss { admit: true };
        }
        // Cache is full: promote on the second miss using a direct-mapped
        // fixed-size admission filter (no heap allocation, O(1)).
        let idx = (hash_key(key) as usize) & (self.cand_keys.len() - 1);
        if self.cand_keys[idx] == key {
            self.cand_counts[idx] = self.cand_counts[idx].saturating_add(1);
            self.cand_stamps[idx] = self.tick;
            if self.cand_counts[idx] >= 2 {
                CacheAccess::Miss { admit: true }
            } else {
                CacheAccess::Miss { admit: false }
            }
        } else {
            self.cand_keys[idx] = key;
            self.cand_counts[idx] = 1;
            self.cand_stamps[idx] = self.tick;
            CacheAccess::Miss { admit: false }
        }
    }

    /// Pin one expert's gate/up/down bytes. Returns the destination slot, or
    /// `None` when capacity is zero or the expert exceeds `slot_stride`.
    pub fn insert(
        &mut self,
        layer: u32,
        expert: u32,
        gate: &[u8],
        up: &[u8],
        down: &[u8],
    ) -> Option<usize> {
        let total = gate.len() + up.len() + down.len();
        if self.capacity == 0 || total > self.slot_stride {
            return None;
        }
        let key = Self::key(layer, expert);
        if let Some(slot) = self.keys.iter().position(|&k| k == key) {
            // Already resident (e.g. concurrent/duplicate admission).
            let base = slot * self.slot_stride;
            self.data[base..base + gate.len()].copy_from_slice(gate);
            let o = base + gate.len();
            self.data[o..o + up.len()].copy_from_slice(up);
            let o = o + up.len();
            self.data[o..o + down.len()].copy_from_slice(down);
            return Some(slot);
        }
        let slot = if let Some(s) = self.keys.iter().position(|&k| k == u64::MAX) {
            s
        } else {
            // Weighted LFU with LRU tie-break; capacity is normally small
            // (tens of experts), so a linear scan is cache-friendly and fast.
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
        if !self.cand_keys.is_empty() {
            let idx = (hash_key(key) as usize) & (self.cand_keys.len() - 1);
            if self.cand_keys[idx] == key {
                self.cand_keys[idx] = u64::MAX;
                self.cand_counts[idx] = 0;
            }
        }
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
    fn admission_lfu_lru_eviction_and_zero_capacity_streaming() {
        let mut cache = MoeHotCache::try_new(2, 6).unwrap();
        let touch = |cache: &mut MoeHotCache, layer: u32, e: u32, val: u8| -> Option<usize> {
            match cache.access(layer, e) {
                CacheAccess::Hit(s) => Some(s),
                CacheAccess::Miss { admit } => {
                    if admit {
                        cache.insert(layer, e, &[val, val], &[val], &[val, val, val])
                    } else {
                        None
                    }
                }
            }
        };
        // Free slots fill eagerly.
        assert_eq!(touch(&mut cache, 0, 1, 11), Some(0));
        assert_eq!(touch(&mut cache, 0, 2, 22), Some(1));
        // Touch A -> freq 2; B stays freq 1.
        assert_eq!(touch(&mut cache, 0, 1, 11), Some(0));
        // C misses once: cache full, admission filter holds it without copy.
        assert_eq!(touch(&mut cache, 0, 3, 33), None);
        assert!(!cache.contains(0, 3));
        // C misses a second time: admitted, evicts lower-frequency B.
        assert_eq!(touch(&mut cache, 0, 3, 33), Some(1));
        assert!(cache.contains(0, 1));
        assert!(!cache.contains(0, 2));
        assert!(cache.contains(0, 3));
        let st = cache.stats();
        assert_eq!((st.hits, st.misses, st.evictions), (1, 4, 1), "{st:?}");
        assert_eq!(cache.slot_slice(0, 0, 2), &[11u8, 11]);
        assert_eq!(cache.slot_slice(1, 3, 3), &[33u8, 33, 33]);

        let mut zero = MoeHotCache::try_new(0, 6).unwrap();
        assert_eq!(zero.access(0, 1), CacheAccess::Miss { admit: false });
        assert_eq!(zero.insert(0, 1, &[1], &[1], &[1]), None);
        assert_eq!(zero.stats().misses, 1);
        assert_eq!(zero.bytes(), 0);
    }
}
