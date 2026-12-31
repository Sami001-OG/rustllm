//! M03 experimental expert-level page-retention policy (`moe-page-policy`
//! feature, default off).
//!
//! Policy selected from M02 evidence: frequency-based (LFU with LRU and expert
//! id tie-breaking) retention of routed-expert mapped pages, without copying
//! weights to the heap. Metadata is built once at model load:
//!
//! * every routed expert is keyed by `(model mapping, shard=0, layer, expert)`;
//! * only whole OS pages wholly contained inside an expert's gate/up/down
//!   projection slice are owned by that expert; partial/shared edge pages are
//!   counted and never passed to `MADV_DONTNEED`/`fadvise` by this policy;
//! * shared-expert and dense/non-expert layer tensors keep the existing
//!   whole-layer release policy (they are never keyed as routed experts);
//! * pages are released only at the existing end-of-layer point after all
//!   consumers of that layer (including parallel expert tasks) have joined;
//! * runtime frequency/retention/tie-break arrays are preallocated at engine
//!   construction, so observe/release/reset perform no heap allocation.
//!
//! Prefetch is intentionally left unchanged in this patch; any expert prefetch
//! change must be measured separately.

use crate::config::ModelConfig;
use crate::error::CoreError;
use crate::gguf::GgufFile;

/// Page-aligned mapping byte range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoePageRange {
    pub offset: usize,
    pub len: usize,
}

/// Key identifying one routed expert in the owning model mapping/shard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeExpertKey {
    /// Identity of the owning mmap/model instance (not a persistent file hash).
    pub model_id: u64,
    /// Owning shard/mapping index (generic Model maps a single file, so 0;
    /// split models will carry their owning shard here).
    pub shard: u32,
    pub layer: u32,
    pub expert: u32,
}

/// Precomputed metadata for one routed expert's page ownership.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoeExpertPageMeta {
    pub key: MoeExpertKey,
    /// Actual gate + up + down payload bytes for this expert.
    pub expert_bytes: u64,
    /// Bytes in whole pages wholly owned by this expert's projection slices.
    pub owned_bytes: u64,
    /// Partial edge pages shared with neighboring data across all three
    /// projection slices (deduplicated per expert).
    pub shared_edge_pages: u32,
    /// Page footprint of `shared_edge_pages` (`pages * page_size`).
    pub shared_edge_bytes: u64,
    range_start: u32,
    range_len: u32,
}

/// Aggregate page-accounting totals for one model's routed experts.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoePagePlanTotals {
    pub expert_bytes: u64,
    pub owned_bytes: u64,
    pub shared_edge_pages: u64,
    pub shared_edge_bytes: u64,
    pub experts: usize,
    pub owned_ranges: usize,
}

/// Startup-built metadata for all routed-expert owned pages and non-expert
/// layer release ranges.
pub struct MoeExpertPagePlan {
    model_id: u64,
    n_layers: usize,
    n_expert: usize,
    page_size: usize,
    layers_present: Vec<bool>,
    layer_meta_starts: Vec<u32>,
    metas: Vec<MoeExpertPageMeta>,
    ranges: Vec<MoePageRange>,
    nonexpert_starts: Vec<u32>,
    nonexpert_ranges: Vec<MoePageRange>,
}

fn layer_index(name: &str, n_layers: usize) -> Option<usize> {
    let rest = name.strip_prefix("blk.")?;
    let dot = rest.find('.')?;
    let idx = rest[..dot].parse::<usize>().ok()?;
    (idx < n_layers).then_some(idx)
}

fn is_routed_expert_tensor(suffix: &str) -> bool {
    matches!(
        suffix,
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
    )
}

fn stacked_slices(
    gguf: &GgufFile,
    name: &str,
    n_expert: usize,
    rows_per_expert: usize,
    cols: usize,
) -> Result<(usize, usize), CoreError> {
    let view = gguf
        .tensor(name)
        .ok_or_else(|| CoreError::Config(format!("missing routed expert tensor `{name}`")))?;
    let dims = view.dims();
    if dims != [cols as u64, rows_per_expert as u64, n_expert as u64] {
        return Err(CoreError::Config(format!(
            "tensor `{name}` has dims {dims:?}, expected [{cols}, {rows_per_expert}, {n_expert}]"
        )));
    }
    let row_bytes = view
        .ty()
        .row_bytes(cols)
        .ok_or_else(|| CoreError::Config(format!("unsupported expert shape for `{name}`")))?;
    let expert_bytes = rows_per_expert
        .checked_mul(row_bytes)
        .ok_or_else(|| CoreError::Config(format!("expert byte size overflow for `{name}`")))?;
    Ok((view.file_offset(), expert_bytes))
}

impl MoeExpertPagePlan {
    /// Build metadata from GGUF tensor info only (no weight payload reads).
    pub fn build(gguf: &GgufFile, cfg: &ModelConfig) -> Result<Self, CoreError> {
        if cfg.n_expert == 0 || cfg.n_layers == 0 {
            return Err(CoreError::Config(
                "MoeExpertPagePlan requires a positive layer/expert count".into(),
            ));
        }
        let page = gguf.page_size();
        let model_id = gguf.base_addr() as u64;
        let n_layers = cfg.n_layers;
        let n_expert = cfg.n_expert;
        let mut layers_present = vec![false; n_layers];
        let mut nonexpert_ranges: Vec<MoePageRange> = Vec::new();
        let mut nonexpert_starts = Vec::with_capacity(n_layers + 1);
        // Build non-expert ranges in one pass; routed expert tensors are
        // handled separately by expert-owned page ranges.
        let mut per_layer_nonexpert: Vec<Vec<MoePageRange>> = vec![Vec::new(); n_layers];
        for view in gguf.tensors() {
            let Some(layer) = layer_index(view.name(), n_layers) else {
                continue;
            };
            layers_present[layer] = true;
            let rest = &view.name()["blk.".len()..];
            let suffix = rest.split_once('.').map(|(_, s)| s).unwrap_or("");
            if is_routed_expert_tensor(suffix) {
                continue;
            }
            if let Some((offset, len)) =
                gguf.full_page_subrange(view.file_offset(), view.byte_len())
            {
                per_layer_nonexpert[layer].push(MoePageRange { offset, len });
            }
        }
        // Flatten non-expert ranges into CSR form.
        nonexpert_ranges.clear();
        nonexpert_starts.clear();
        for layer in 0..n_layers {
            nonexpert_starts.push(nonexpert_ranges.len() as u32);
            nonexpert_ranges.extend_from_slice(&per_layer_nonexpert[layer]);
        }
        nonexpert_starts.push(nonexpert_ranges.len() as u32);

        let mut metas = Vec::with_capacity(n_layers.saturating_mul(n_expert));
        let mut ranges: Vec<MoePageRange> = Vec::new();
        let mut layer_meta_starts = Vec::with_capacity(n_layers + 1);
        for layer in 0..n_layers {
            layer_meta_starts.push(metas.len() as u32);
            if !layers_present[layer] {
                continue;
            }
            let gate = stacked_slices(
                gguf,
                &format!("blk.{layer}.ffn_gate_exps.weight"),
                n_expert,
                cfg.n_ff_exp,
                cfg.n_embd,
            )?;
            let up = stacked_slices(
                gguf,
                &format!("blk.{layer}.ffn_up_exps.weight"),
                n_expert,
                cfg.n_ff_exp,
                cfg.n_embd,
            )?;
            let down = stacked_slices(
                gguf,
                &format!("blk.{layer}.ffn_down_exps.weight"),
                n_expert,
                cfg.n_embd,
                cfg.n_ff_exp,
            )?;
            for expert in 0..n_expert {
                let mut expert_bytes = 0u64;
                let mut owned_bytes = 0u64;
                let mut edge_pages: Vec<usize> = Vec::new();
                let range_start = ranges.len();
                for &(base, per_expert) in &[gate, up, down] {
                    let start = base
                        .checked_add(expert.checked_mul(per_expert).ok_or_else(|| {
                            CoreError::Config("expert slice offset overflow".into())
                        })?)
                        .ok_or_else(|| CoreError::Config("expert slice offset overflow".into()))?;
                    let end = start
                        .checked_add(per_expert)
                        .ok_or_else(|| CoreError::Config("expert slice end overflow".into()))?;
                    if end > gguf.bytes().len() {
                        return Err(CoreError::Config("expert slice out of mapping bounds".into()));
                    }
                    expert_bytes = expert_bytes.saturating_add(per_expert as u64);
                    let first_page = start / page;
                    let last_page = (end - 1) / page;
                    let (full_first_page, full_last_page_excl) =
                        if let Some((offset, len)) = gguf.full_page_subrange(start, per_expert) {
                            ranges.push(MoePageRange { offset, len });
                            owned_bytes = owned_bytes.saturating_add(len as u64);
                            (offset / page, (offset + len) / page)
                        } else {
                            (0usize, 0usize)
                        };
                    for p in first_page..=last_page {
                        if full_last_page_excl == 0
                            || p < full_first_page
                            || p >= full_last_page_excl
                        {
                            edge_pages.push(p);
                        }
                    }
                }
                edge_pages.sort_unstable();
                edge_pages.dedup();
                let shared_edge_pages = edge_pages.len() as u32;
                metas.push(MoeExpertPageMeta {
                    key: MoeExpertKey {
                        model_id,
                        shard: 0,
                        layer: layer as u32,
                        expert: expert as u32,
                    },
                    expert_bytes,
                    owned_bytes,
                    shared_edge_pages,
                    shared_edge_bytes: (shared_edge_pages as u64).saturating_mul(page as u64),
                    range_start: range_start as u32,
                    range_len: (ranges.len() - range_start) as u32,
                });
            }
        }
        layer_meta_starts.push(metas.len() as u32);
        Ok(Self {
            model_id,
            n_layers,
            n_expert,
            page_size: page,
            layers_present,
            layer_meta_starts,
            metas,
            ranges,
            nonexpert_starts,
            nonexpert_ranges,
        })
    }

    pub fn model_id(&self) -> u64 {
        self.model_id
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    pub fn page_size(&self) -> usize {
        self.page_size
    }

    pub fn is_moe_layer(&self, layer: usize) -> bool {
        self.layers_present.get(layer).copied().unwrap_or(false)
    }

    pub fn meta(&self, layer: usize, expert: usize) -> Option<&MoeExpertPageMeta> {
        if !self.is_moe_layer(layer) || expert >= self.n_expert {
            return None;
        }
        let start = *self.layer_meta_starts.get(layer)? as usize;
        self.metas.get(start + expert)
    }

    pub fn layer_metas(&self, layer: usize) -> &[MoeExpertPageMeta] {
        if layer >= self.n_layers {
            return &[];
        }
        let start = self.layer_meta_starts[layer] as usize;
        let end = self.layer_meta_starts[layer + 1] as usize;
        &self.metas[start..end]
    }

    pub fn ranges_for(&self, meta: &MoeExpertPageMeta) -> &[MoePageRange] {
        let start = meta.range_start as usize;
        let end = start + meta.range_len as usize;
        &self.ranges[start..end]
    }

    pub fn totals(&self) -> MoePagePlanTotals {
        let mut t = MoePagePlanTotals {
            experts: self.metas.len(),
            owned_ranges: self.ranges.len(),
            ..Default::default()
        };
        for m in &self.metas {
            t.expert_bytes = t.expert_bytes.saturating_add(m.expert_bytes);
            t.owned_bytes = t.owned_bytes.saturating_add(m.owned_bytes);
            t.shared_edge_pages = t.shared_edge_pages.saturating_add(m.shared_edge_pages as u64);
            t.shared_edge_bytes = t.shared_edge_bytes.saturating_add(m.shared_edge_bytes);
        }
        t
    }

    pub(crate) fn release_nonexpert_layer(
        &self,
        gguf: &GgufFile,
        layer: usize,
        evict_file_cache: bool,
    ) {
        let Some(start) = self.nonexpert_starts.get(layer).copied() else {
            return;
        };
        let Some(end) = self.nonexpert_starts.get(layer + 1).copied() else {
            return;
        };
        for r in &self.nonexpert_ranges[start as usize..end as usize] {
            gguf.advise_discard_aligned(r.offset, r.len);
            if evict_file_cache {
                gguf.advise_file_cache_dontneed(r.offset, r.len);
            }
        }
    }
}

/// Runtime policy statistics (all counters are cumulative since construction
/// or the last `reset()`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeExpertPolicyStats {
    pub enabled: bool,
    pub budget_bytes: u64,
    pub accesses: u64,
    pub releases: u64,
    pub retained_experts: u64,
    pub evicted_experts: u64,
    pub discard_ranges: u64,
    pub discard_bytes: u64,
    pub shared_edge_pages_accounted: u64,
    pub shared_edge_bytes_accounted: u64,
}

/// Preallocated runtime state for the experimental expert-level page policy.
pub struct MoeExpertPageState {
    n_layers: usize,
    n_expert: usize,
    enabled: bool,
    budget_bytes: u64,
    freqs: Vec<u32>,
    last_used: Vec<u64>,
    retained: Vec<bool>,
    order: Vec<u32>,
    tick: u64,
    stats: MoeExpertPolicyStats,
}

impl MoeExpertPageState {
    pub fn new(n_layers: usize, n_expert: usize) -> Self {
        let slots = n_layers
            .checked_mul(n_expert)
            .expect("MoE page policy slot overflow");
        Self {
            n_layers,
            n_expert,
            enabled: false,
            budget_bytes: 0,
            freqs: vec![0u32; slots],
            last_used: vec![0u64; slots],
            retained: vec![false; slots],
            order: vec![0u32; n_expert],
            tick: 0,
            stats: MoeExpertPolicyStats::default(),
        }
    }

    pub fn enabled(&self) -> bool {
        self.enabled
    }

    pub fn budget_bytes(&self) -> u64 {
        self.budget_bytes
    }

    /// Switch candidate on/off and set the per-layer hot owned-page budget.
    /// Resets frequencies/retention/stats in place; call before inference.
    pub fn configure(&mut self, enabled: bool, budget_bytes: u64) {
        self.enabled = enabled;
        self.budget_bytes = budget_bytes;
        self.reset();
    }

    /// Clear frequencies, retention and statistics in place (no allocation).
    pub fn reset(&mut self) {
        self.freqs.fill(0);
        self.last_used.fill(0);
        self.retained.fill(false);
        self.tick = 0;
        self.stats = MoeExpertPolicyStats {
            enabled: self.enabled,
            budget_bytes: self.budget_bytes,
            ..Default::default()
        };
    }

    pub fn stats(&self) -> MoeExpertPolicyStats {
        self.stats
    }

    /// Retained mask for a layer as of the most recent release.
    pub fn retained_mask(&self, layer: usize) -> Option<&[bool]> {
        if layer >= self.n_layers {
            return None;
        }
        let base = layer * self.n_expert;
        Some(&self.retained[base..base + self.n_expert])
    }

    #[inline]
    pub fn observe(&mut self, layer: u32, expert: u32) {
        if !self.enabled {
            return;
        }
        let Some(idx) = (layer as usize)
            .checked_mul(self.n_expert)
            .and_then(|b| b.checked_add(expert as usize))
        else {
            return;
        };
        if idx >= self.freqs.len() {
            return;
        }
        self.tick = self.tick.saturating_add(1);
        self.freqs[idx] = self.freqs[idx].saturating_add(1);
        self.last_used[idx] = self.tick;
        self.stats.accesses = self.stats.accesses.saturating_add(1);
    }

    /// Choose frequency-ranked retained experts for `layer` under the owned
    /// page budget and discard owned whole-page ranges of non-retained experts
    /// that were observed. Shared edge pages are accounted and never advised.
    /// Must be called only after all consumers of the layer have finished.
    pub fn release_layer(
        &mut self,
        plan: &MoeExpertPagePlan,
        gguf: &GgufFile,
        layer: usize,
        evict_file_cache: bool,
    ) {
        if !self.enabled || layer >= self.n_layers || layer >= plan.n_layers {
            return;
        }
        plan.release_nonexpert_layer(gguf, layer, evict_file_cache);
        let metas = plan.layer_metas(layer);
        if metas.is_empty() {
            return;
        }
        let base = layer * self.n_expert;
        let n = self.n_expert.min(metas.len());
        {
            let freqs = &self.freqs[base..base + n];
            let last = &self.last_used[base..base + n];
            let order = &mut self.order;
            for (i, slot) in order.iter_mut().enumerate().take(n) {
                *slot = i as u32;
            }
            order.sort_unstable_by(|&a, &b| {
                let ai = a as usize;
                let bi = b as usize;
                freqs[bi]
                    .cmp(&freqs[ai])
                    .then_with(|| last[bi].cmp(&last[ai]))
                    .then_with(|| ai.cmp(&bi))
            });
        }
        let retained = &mut self.retained[base..base + n];
        retained.fill(false);
        let mut remaining = self.budget_bytes;
        for &e in self.order.iter().take(n) {
            let ei = e as usize;
            if self.freqs[base + ei] == 0 {
                continue;
            }
            let owned = metas[ei].owned_bytes;
            if owned <= remaining {
                retained[ei] = true;
                remaining -= owned;
            }
        }
        self.stats.releases = self.stats.releases.saturating_add(1);
        for (ei, meta) in metas.iter().enumerate().take(n) {
            self.stats.shared_edge_pages_accounted = self
                .stats
                .shared_edge_pages_accounted
                .saturating_add(meta.shared_edge_pages as u64);
            self.stats.shared_edge_bytes_accounted = self
                .stats
                .shared_edge_bytes_accounted
                .saturating_add(meta.shared_edge_bytes);
            let freq = self.freqs[base + ei];
            if retained[ei] {
                self.stats.retained_experts = self.stats.retained_experts.saturating_add(1);
            } else if freq > 0 {
                self.stats.evicted_experts = self.stats.evicted_experts.saturating_add(1);
                let ranges = plan.ranges_for(meta);
                self.stats.discard_ranges = self
                    .stats
                    .discard_ranges
                    .saturating_add(ranges.len() as u64);
                for r in ranges {
                    self.stats.discard_bytes = self.stats.discard_bytes.saturating_add(r.len as u64);
                    gguf.advise_discard_aligned(r.offset, r.len);
                    if evict_file_cache {
                        gguf.advise_file_cache_dontneed(r.offset, r.len);
                    }
                }
            }
        }
    }
}
