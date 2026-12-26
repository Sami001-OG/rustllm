//! Token sampling: greedy, temperature, top-k, top-p (nucleus), min-p, and
//! repetition / presence / frequency penalties.
//! All working buffers are pre-allocated by [`SamplingScratch`]; sampling a
//! token performs zero heap allocation, including when penalties are active.

#[derive(Clone, Debug)]
pub struct SampleParams {
    /// 0.0 (or negative) selects greedy argmax.
    pub temperature: f32,
    /// 0 disables top-k filtering.
    pub top_k: usize,
    /// 1.0 disables nucleus filtering.
    pub top_p: f32,
    /// Min-p threshold relative to the highest candidate probability
    /// (0.0 disables). Applied after top-k softmax and before top-p.
    pub min_p: f32,
    /// Repetition penalty (>1.0 discourages tokens already in the history
    /// window; 1.0 disables). Positive logits are divided and non-positive
    /// logits multiplied by this factor once per distinct token in the window.
    pub repeat_penalty: f32,
    /// Number of most recent history tokens considered by the penalties
    /// (0 disables all history penalties).
    pub repeat_last_n: usize,
    /// Additive penalty subtracted once per distinct token in the window.
    pub presence_penalty: f32,
    /// Additive penalty subtracted per occurrence in the window.
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Default for SampleParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 40,
            top_p: 0.95,
            min_p: 0.0,
            repeat_penalty: 1.0,
            repeat_last_n: 64,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 42,
        }
    }
}

/// Small deterministic PRNG (xorshift64*).
#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        // Avoid the zero fixed point; splitmix64 scramble gives good initial state.
        let mut z = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        Self { state: if z == 0 { 0x2545_f491_4f6c_dd1d } else { z } }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Uniform float in [0, 1).
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / 16_777_216.0)
    }
}

/// Pre-allocated sampling workspace (one per engine).
pub struct SamplingScratch {
    indices: Vec<u32>,
    probs: Vec<f32>,
    /// Reusable 2048-bin histogram for two-pass radix top-p cutoff selection.
    buckets: Vec<f32>,
    /// Working copy of logits when history penalties are applied; avoids
    /// mutating the caller's logits buffer and avoids per-token allocation.
    adjusted: Vec<f32>,
}

impl SamplingScratch {
    pub fn new(vocab: usize) -> Self {
        Self::try_new(vocab).expect("failed to allocate SamplingScratch")
    }

    /// Fallible allocation of the sampling workspace.
    pub fn try_new(vocab: usize) -> Result<Self, crate::error::CoreError> {
        if vocab == 0 || vocab > u32::MAX as usize {
            return Err(crate::error::CoreError::Config(format!(
                "invalid sampling vocabulary size {vocab}"
            )));
        }
        let mut indices: Vec<u32> = Vec::new();
        indices
            .try_reserve_exact(vocab)
            .map_err(|_| crate::error::CoreError::Config(format!("failed to reserve {vocab} sampling indices")))?;
        for i in 0..vocab {
            indices.push(i as u32);
        }
        let probs = crate::error::zeroed_vec(vocab, "sampling probabilities")?;
        let adjusted = crate::error::zeroed_vec(vocab, "sampling penalty logits")?;
        let buckets = crate::error::zeroed_vec(2048, "sampling radix buckets")?;
        Ok(Self { indices, probs, buckets, adjusted })
    }

    pub fn bytes(&self) -> usize {
        self.indices.len() * core::mem::size_of::<u32>()
            + (self.probs.len() + self.adjusted.len() + self.buckets.len()) * core::mem::size_of::<f32>()
    }
}

#[inline]
fn logit_at(logits: &[f32], idx: u32) -> f32 {
    let v = logits[idx as usize];
    if v.is_nan() {
        f32::NEG_INFINITY
    } else {
        v
    }
}

#[inline(never)]
fn select_top_k_logits(logits: &[f32], idx: &mut [u32], k: usize) {
    idx.select_nth_unstable_by(k - 1, |&a, &b| {
        logit_at(logits, b)
            .partial_cmp(&logit_at(logits, a))
            .unwrap_or(core::cmp::Ordering::Equal)
    });
}

#[inline(never)]
fn sort_candidates_desc(probs: &[f32], cand: &mut [u32]) {
    cand.sort_unstable_by(|&a, &b| {
        probs[b as usize]
            .partial_cmp(&probs[a as usize])
            .unwrap_or(core::cmp::Ordering::Equal)
    });
}

/// Sample one token id from `logits` without any history penalties.
///
/// Numerically stable softmax is computed over the top-k candidates only,
/// optional min-p filtering drops candidates below `min_p * p_max`, and
/// optional nucleus truncation keeps the smallest set of highest probability
/// tokens whose cumulative mass reaches `top_p`.
pub fn sample_token(
    logits: &[f32],
    params: &SampleParams,
    scratch: &mut SamplingScratch,
    rng: &mut Rng,
) -> u32 {
    let n = logits.len();
    assert!(n > 0, "cannot sample from empty logits");
    assert!(scratch.indices.len() >= n && scratch.probs.len() >= n);
    let SamplingScratch { indices, probs, buckets, .. } = scratch;
    sample_impl(
        logits,
        params,
        &mut indices[..n],
        &mut probs[..n],
        buckets,
        rng,
    )
}

/// Apply repetition, presence and frequency penalties to a working copy of
/// `logits`, considering only the last `repeat_last_n` entries of `history`.
fn apply_history_penalties(
    logits: &[f32],
    history: &[u32],
    params: &SampleParams,
    adjusted: &mut [f32],
) {
    let n = logits.len();
    for (dst, &v) in adjusted[..n].iter_mut().zip(logits.iter()) {
        *dst = if v.is_nan() { f32::NEG_INFINITY } else { v };
    }
    let window = params.repeat_last_n.min(history.len());
    if window == 0 {
        return;
    }
    let recent = &history[history.len() - window..];
    let repeat_active = params.repeat_penalty.is_finite()
        && params.repeat_penalty > 0.0
        && params.repeat_penalty != 1.0;
    let presence = if params.presence_penalty.is_finite() {
        params.presence_penalty
    } else {
        0.0
    };
    let frequency = if params.frequency_penalty.is_finite() {
        params.frequency_penalty
    } else {
        0.0
    };
    for (k, &tok) in recent.iter().enumerate() {
        let idx = tok as usize;
        if idx >= n {
            continue;
        }
        let first = !recent[..k].contains(&tok);
        if first {
            let v = &mut adjusted[idx];
            if repeat_active {
                if *v > 0.0 {
                    *v /= params.repeat_penalty;
                } else {
                    *v *= params.repeat_penalty;
                }
            }
            *v -= presence;
        }
        if frequency != 0.0 {
            adjusted[idx] -= frequency;
        }
    }
}

/// Sample one token id from `logits` applying repetition / presence /
/// frequency penalties against `history` first. The penalty window is the
/// last `params.repeat_last_n` entries of `history` (typically prompt ids
/// followed by generated ids). Performs no heap allocation.
pub fn sample_token_with_history(
    logits: &[f32],
    history: &[u32],
    params: &SampleParams,
    scratch: &mut SamplingScratch,
    rng: &mut Rng,
) -> u32 {
    let n = logits.len();
    assert!(n > 0, "cannot sample from empty logits");
    assert!(scratch.indices.len() >= n && scratch.probs.len() >= n);
    assert!(scratch.adjusted.len() >= n);
    let penalties_active = params.repeat_last_n > 0
        && !history.is_empty()
        && ((params.repeat_penalty.is_finite()
            && params.repeat_penalty > 0.0
            && params.repeat_penalty != 1.0)
            || (params.presence_penalty.is_finite() && params.presence_penalty != 0.0)
            || (params.frequency_penalty.is_finite() && params.frequency_penalty != 0.0));
    if !penalties_active {
        return sample_token(logits, params, scratch, rng);
    }
    let SamplingScratch { indices, probs, buckets, adjusted } = scratch;
    apply_history_penalties(logits, history, params, adjusted);
    sample_impl(
        &adjusted[..n],
        params,
        &mut indices[..n],
        &mut probs[..n],
        buckets,
        rng,
    )
}

fn sample_impl(
    logits: &[f32],
    params: &SampleParams,
    idx: &mut [u32],
    probs: &mut [f32],
    buckets: &mut [f32],
    rng: &mut Rng,
) -> u32 {
    let n = logits.len();
    debug_assert!(idx.len() >= n && probs.len() >= n);

    // Greedy / argmax.
    if params.temperature <= 0.0 || params.top_k == 1 {
        let mut best = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            let v = if v.is_nan() { f32::NEG_INFINITY } else { v };
            if v > best_v {
                best_v = v;
                best = i as u32;
            }
        }
        return best;
    }

    let inv_temp = 1.0 / params.temperature.max(1e-6);
    let mut max_logit = f32::NEG_INFINITY;
    for &v in logits {
        let v = if v.is_nan() { f32::NEG_INFINITY } else { v };
        if v > max_logit {
            max_logit = v;
        }
    }
    if !max_logit.is_finite() {
        return 0;
    }

    let k = if params.top_k == 0 || params.top_k >= n {
        n
    } else {
        params.top_k
    };

    for (i, slot) in idx.iter_mut().enumerate() {
        *slot = i as u32;
    }
    if k < n {
        select_top_k_logits(logits, idx, k);
    }
    let cand = &mut idx[..k];

    // Softmax over the candidate set.
    let mut total = 0.0f32;
    for &t in cand.iter() {
        let v = logit_at(logits, t);
        let p = if v == f32::NEG_INFINITY {
            0.0
        } else {
            ((v - max_logit) * inv_temp).exp()
        };
        probs[t as usize] = p;
        total += p;
    }
    if !(total > 0.0) || !total.is_finite() {
        return cand[0];
    }

    // Min-p filtering relative to the most probable top-k candidate,
    // before top-p and before renormalizing the sampling distribution.
    let min_p = if params.min_p.is_finite() {
        params.min_p.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if min_p > 0.0 {
        let mut max_p = 0.0f32;
        let mut best_t = cand[0];
        for &t in cand.iter() {
            let p = probs[t as usize];
            if p > max_p {
                max_p = p;
                best_t = t;
            }
        }
        let threshold = min_p * max_p;
        if threshold > 0.0 {
            let mut kept_total = 0.0f32;
            for &t in cand.iter() {
                let p = probs[t as usize];
                if p < threshold {
                    probs[t as usize] = 0.0;
                } else {
                    kept_total += p;
                }
            }
            if kept_total > 0.0 && kept_total.is_finite() {
                total = kept_total;
            } else {
                return best_t;
            }
        }
    }

    let top_p = params.top_p.clamp(0.0, 1.0);
    if top_p <= 0.0 {
        // Nucleus with zero mass degenerates to the most likely token.
        let mut best = cand[0];
        let mut best_p = -1.0f32;
        for &t in cand.iter() {
            let p = probs[t as usize];
            if p > best_p {
                best_p = p;
                best = t;
            }
        }
        return best;
    }

    if top_p >= 1.0 {
        // No nucleus truncation: draw over the full top-k candidate set.
        let mut target = rng.next_f32() * total;
        let mut last = cand[0];
        for &t in cand.iter() {
            let p = probs[t as usize];
            if p <= 0.0 {
                continue;
            }
            last = t;
            if target < p {
                return t;
            }
            target -= p;
        }
        return last;
    }

    let mass_target = top_p * total;

    if k <= 256 {
        // Small candidate sets: sorting is cheap and gives exact nucleus order.
        sort_candidates_desc(probs, cand);
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        while keep < k {
            cum += probs[cand[keep] as usize];
            keep += 1;
            if cum >= mass_target {
                break;
            }
        }
        keep = keep.max(1);
        let mut target = rng.next_f32() * cum;
        let mut last = cand[0];
        for &t in cand[..keep].iter() {
            let p = probs[t as usize];
            if p <= 0.0 {
                continue;
            }
            last = t;
            if target < p {
                return t;
            }
            target -= p;
        }
        return last;
    }

    // Large top-p candidate set (e.g. top_k disabled with a 150k vocabulary):
    // avoid an O(V log V) sort and avoid repeated binary-search passes. Two
    // 2048-bin radix passes on the monotonic IEEE-754 bit pattern of positive
    // probabilities locate a cutoff with ~14 mantissa bits of resolution:
    //   pass 1: top 11 bits  = sign/exponent/top 3 mantissa bits
    //   pass 2: next 11 bits for tokens in the boundary bucket only
    // Tokens with key >= threshold are kept; categorical sampling is
    // order-independent, so no sorted order is needed.
    const RADIX: usize = 2048;
    let radix_buckets = &mut buckets[..RADIX];
    radix_buckets.fill(0.0);
    for &t in cand.iter() {
        let p = probs[t as usize];
        if p > 0.0 {
            let b = (p.to_bits() >> 20) as usize;
            radix_buckets[b] += p;
        }
    }
    let mut acc = 0.0f32;
    let mut cut_bucket = RADIX - 1;
    loop {
        let m = radix_buckets[cut_bucket];
        if acc + m >= mass_target || cut_bucket == 0 {
            break;
        }
        acc += m;
        cut_bucket -= 1;
    }
    let remaining = (mass_target - acc).max(0.0);
    radix_buckets.fill(0.0);
    for &t in cand.iter() {
        let p = probs[t as usize];
        if p > 0.0 && (p.to_bits() >> 20) as usize == cut_bucket {
            let sub = ((p.to_bits() >> 9) & 0x7ff) as usize;
            radix_buckets[sub] += p;
        }
    }
    let mut acc2 = 0.0f32;
    let mut cut_sub = RADIX - 1;
    loop {
        let m = radix_buckets[cut_sub];
        if acc2 + m >= remaining || cut_sub == 0 {
            break;
        }
        acc2 += m;
        cut_sub -= 1;
    }
    let threshold_key = ((cut_bucket as u32) << 20) | ((cut_sub as u32) << 9);
    let mut kept_total = 0.0f32;
    for &t in cand.iter() {
        let p = probs[t as usize];
        if p > 0.0 && (p.to_bits() & !0x1ff) >= threshold_key {
            kept_total += p;
        }
    }
    if !(kept_total > 0.0) {
        // Numerical fallback: keep only the most probable token.
        let mut best = cand[0];
        let mut best_p = -1.0f32;
        for &t in cand.iter() {
            let p = probs[t as usize];
            if p > best_p {
                best_p = p;
                best = t;
            }
        }
        return best;
    }
    let mut target = rng.next_f32() * kept_total;
    let mut last = cand[0];
    for &t in cand.iter() {
        let p = probs[t as usize];
        if p <= 0.0 || (p.to_bits() & !0x1ff) < threshold_key {
            continue;
        }
        last = t;
        if target < p {
            return t;
        }
        target -= p;
    }
    last
}

/// Fill `out[..logits.len()]` with the exact normalized sampling
/// distribution implied by `logits`, optional history penalties and
/// `params` (same temperature/top-k/min-p/top-p semantics as
/// [`sample_token_with_history`]). Performs zero heap allocations.
/// Returns a deterministic fallback token when the distribution degenerates
/// to a single point (greedy/top_k=1/top_p<=0/invalid mass); otherwise returns
/// `u32::MAX` and the caller can sample via [`sample_from_distribution`].
pub fn fill_sampling_distribution(
    logits: &[f32],
    history: Option<&[u32]>,
    params: &SampleParams,
    scratch: &mut SamplingScratch,
    out: &mut [f32],
) -> u32 {
    let n = logits.len();
    assert!(n > 0 && out.len() >= n);
    for v in out[..n].iter_mut() {
        *v = 0.0;
    }
    let SamplingScratch { indices, probs, buckets, adjusted } = scratch;
    let penalties_active = matches!(history, Some(h) if !h.is_empty())
        && params.repeat_last_n > 0
        && ((params.repeat_penalty.is_finite()
            && params.repeat_penalty > 0.0
            && params.repeat_penalty != 1.0)
            || (params.presence_penalty.is_finite() && params.presence_penalty != 0.0)
            || (params.frequency_penalty.is_finite() && params.frequency_penalty != 0.0));
    let src = if penalties_active {
        apply_history_penalties(logits, history.unwrap(), params, &mut adjusted[..n]);
        &adjusted[..n]
    } else {
        logits
    };
    if params.temperature <= 0.0 || params.top_k == 1 {
        let mut best = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &raw) in src.iter().enumerate() {
            let v = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
            if v > best_v {
                best_v = v;
                best = i as u32;
            }
        }
        if best_v == f32::NEG_INFINITY {
            best = 0;
        }
        out[best as usize] = 1.0;
        return best;
    }
    let inv_temp = 1.0 / params.temperature.max(1e-6);
    let mut max_logit = f32::NEG_INFINITY;
    for &raw in src.iter() {
        let v = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
        if v > max_logit {
            max_logit = v;
        }
    }
    if !max_logit.is_finite() {
        out[0] = 1.0;
        return 0;
    }
    let k = if params.top_k == 0 || params.top_k >= n {
        n
    } else {
        params.top_k
    };
    for (i, slot) in indices[..n].iter_mut().enumerate() {
        *slot = i as u32;
    }
    if k < n {
        select_top_k_logits(src, &mut indices[..n], k);
    }
    let mut total = 0.0f32;
    for i in 0..k {
        let t = indices[i];
        let v = logit_at(src, t);
        let p = if v == f32::NEG_INFINITY {
            0.0
        } else {
            ((v - max_logit) * inv_temp).exp()
        };
        probs[t as usize] = p;
        total += p;
    }
    if !(total > 0.0) || !total.is_finite() {
        let t = indices[0];
        out[t as usize] = 1.0;
        return t;
    }
    let min_p = if params.min_p.is_finite() {
        params.min_p.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if min_p > 0.0 {
        let mut max_p = 0.0f32;
        let mut best_t = indices[0];
        for i in 0..k {
            let t = indices[i];
            let p = probs[t as usize];
            if p > max_p {
                max_p = p;
                best_t = t;
            }
        }
        let threshold = min_p * max_p;
        if threshold > 0.0 {
            let mut kept_total = 0.0f32;
            for i in 0..k {
                let t = indices[i];
                let p = probs[t as usize];
                if p < threshold {
                    probs[t as usize] = 0.0;
                } else {
                    kept_total += p;
                }
            }
            if kept_total > 0.0 && kept_total.is_finite() {
                total = kept_total;
            } else {
                out[best_t as usize] = 1.0;
                return best_t;
            }
        }
    }
    let top_p = params.top_p.clamp(0.0, 1.0);
    if top_p <= 0.0 {
        let mut best = indices[0];
        let mut best_p = -1.0f32;
        for i in 0..k {
            let t = indices[i];
            let p = probs[t as usize];
            if p > best_p {
                best_p = p;
                best = t;
            }
        }
        out[best as usize] = 1.0;
        return best;
    }
    if top_p >= 1.0 {
        for i in 0..k {
            let t = indices[i] as usize;
            out[t] = probs[t] / total;
        }
        return u32::MAX;
    }
    let mass_target = top_p * total;
    if k <= 256 {
        sort_candidates_desc(probs, &mut indices[..k]);
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        while keep < k {
            cum += probs[indices[keep] as usize];
            keep += 1;
            if cum >= mass_target {
                break;
            }
        }
        keep = keep.max(1);
        for i in 0..keep {
            let t = indices[i] as usize;
            out[t] = probs[t] / cum;
        }
        return u32::MAX;
    }
    const RADIX: usize = 2048;
    let radix_buckets = &mut buckets[..RADIX];
    radix_buckets.fill(0.0);
    for i in 0..k {
        let t = indices[i];
        let p = probs[t as usize];
        if p > 0.0 {
            radix_buckets[(p.to_bits() >> 20) as usize] += p;
        }
    }
    let mut acc = 0.0f32;
    let mut cut_bucket = RADIX - 1;
    loop {
        let m = radix_buckets[cut_bucket];
        if acc + m >= mass_target || cut_bucket == 0 {
            break;
        }
        acc += m;
        cut_bucket -= 1;
    }
    let remaining = (mass_target - acc).max(0.0);
    radix_buckets.fill(0.0);
    for i in 0..k {
        let t = indices[i];
        let p = probs[t as usize];
        if p > 0.0 && (p.to_bits() >> 20) as usize == cut_bucket {
            radix_buckets[((p.to_bits() >> 9) & 0x7ff) as usize] += p;
        }
    }
    let mut acc2 = 0.0f32;
    let mut cut_sub = RADIX - 1;
    loop {
        let m = radix_buckets[cut_sub];
        if acc2 + m >= remaining || cut_sub == 0 {
            break;
        }
        acc2 += m;
        cut_sub -= 1;
    }
    let threshold_key = ((cut_bucket as u32) << 20) | ((cut_sub as u32) << 9);
    let mut kept_total = 0.0f32;
    for i in 0..k {
        let t = indices[i];
        let p = probs[t as usize];
        if p > 0.0 && (p.to_bits() & !0x1ff) >= threshold_key {
            kept_total += p;
        }
    }
    if !(kept_total > 0.0) {
        let mut best = indices[0];
        let mut best_p = -1.0f32;
        for i in 0..k {
            let t = indices[i];
            let p = probs[t as usize];
            if p > best_p {
                best = t;
                best_p = p;
            }
        }
        out[best as usize] = 1.0;
        return best;
    }
    for i in 0..k {
        let t = indices[i] as usize;
        let p = probs[t];
        if p > 0.0 && (p.to_bits() & !0x1ff) >= threshold_key {
            out[t] = p / kept_total;
        }
    }
    u32::MAX
}

/// Draw one token from a precomputed normalized distribution (zero-alloc,
/// O(vocab) scan).
pub fn sample_from_distribution(dist: &[f32], rng: &mut Rng) -> u32 {
    let mut total = 0.0f64;
    for &p in dist {
        if p > 0.0 {
            total += p as f64;
        }
    }
    if !(total > 0.0) {
        return 0;
    }
    let mut target = (rng.next_f32() as f64) * total;
    let mut last = 0u32;
    for (i, &p) in dist.iter().enumerate() {
        if p <= 0.0 {
            continue;
        }
        last = i as u32;
        if target < p as f64 {
            return last;
        }
        target -= p as f64;
    }
    last
}

/// Sample `x` from normalized distribution `dist` if not greedy; helper
/// combining `fill_sampling_distribution` + deterministic fallback.
pub fn sample_from_filled(
    dist: &[f32],
    fallback: u32,
    rng: &mut Rng,
) -> u32 {
    if fallback != u32::MAX {
        fallback
    } else {
        sample_from_distribution(dist, rng)
    }
}

/// Build the normalized residual distribution `max(0, p - q)` into `out`
/// and sample a correction token from it (zero-alloc). Falls back to
/// sampling `p` if the residual has zero mass (numerical edge case).
pub fn sample_residual(
    p: &[f32],
    q: &[f32],
    out: &mut [f32],
    rng: &mut Rng,
) -> u32 {
    let n = p.len();
    let mut total = 0.0f64;
    for i in 0..n {
        let r = p[i] - q[i];
        let r = if r > 0.0 { r } else { 0.0 };
        out[i] = r;
        total += r as f64;
    }
    if total > 0.0 && total.is_finite() {
        let inv = 1.0 / total as f32;
        for v in out[..n].iter_mut() {
            *v *= inv;
        }
        return sample_from_distribution(&out[..n], rng);
    }
    sample_from_distribution(&p[..n], rng)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_is_argmax() {
        let logits = [0.1, -2.0, 3.5, 3.4, 0.0];
        let mut sc = SamplingScratch::new(logits.len());
        let mut rng = Rng::new(1);
        let p = SampleParams {
            temperature: 0.0,
            ..Default::default()
        };
        assert_eq!(sample_token(&logits, &p, &mut sc, &mut rng), 2);
    }

    #[test]
    fn top_k_one_is_greedy_even_with_temperature() {
        let logits = [0.1, 2.0, 1.0];
        let mut sc = SamplingScratch::new(3);
        let mut rng = Rng::new(7);
        let p = SampleParams {
            temperature: 2.0,
            top_k: 1,
            top_p: 1.0,
            seed: 1,
            ..Default::default()
        };
        assert_eq!(sample_token(&logits, &p, &mut sc, &mut rng), 1);
    }

    #[test]
    fn top_k_and_top_p_restrict_support() {
        let mut logits = vec![-10.0f32; 100];
        logits[7] = 5.0;
        logits[42] = 4.5;
        logits[13] = 0.0;
        let mut sc = SamplingScratch::new(logits.len());
        let p = SampleParams {
            temperature: 1.0,
            top_k: 2,
            top_p: 0.95,
            seed: 123,
            ..Default::default()
        };
        let mut seen = [false; 100];
        let mut rng = Rng::new(99);
        for _ in 0..200 {
            let t = sample_token(&logits, &p, &mut sc, &mut rng);
            assert!(t == 7 || t == 42, "sampled token outside top-2: {t}");
            seen[t as usize] = true;
        }
        assert!(seen[7] && seen[42]);

        // top_p very small collapses to argmax.
        let p = SampleParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.01,
            seed: 123,
            ..Default::default()
        };
        for _ in 0..50 {
            assert_eq!(sample_token(&logits, &p, &mut sc, &mut rng), 7);
        }
    }

    #[test]
    fn top_p_without_top_k_uses_threshold_path() {
        // 4096-vocab logits exercise the large-candidate threshold path. The
        // top three probabilities are e^10, e^9, e^8 (normalized ~0.665,
        // 0.245, 0.090); top_p=0.9 keeps the first two, top_p=0.98 all three.
        let mut logits = vec![-60.0f32; 4096];
        logits[3] = 10.0;
        logits[1000] = 9.0;
        logits[4095] = 8.0;
        let mut sc = SamplingScratch::new(logits.len());
        let mut rng = Rng::new(1234);
        let p90 = SampleParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.90,
            seed: 1,
            ..Default::default()
        };
        let mut seen = [0usize; 4096];
        for _ in 0..1000 {
            let t = sample_token(&logits, &p90, &mut sc, &mut rng) as usize;
            seen[t] += 1;
        }
        assert_eq!(seen[3] + seen[1000], 1000, "top_p=0.9 must keep only tokens 3 and 1000");
        assert!(seen[3] > seen[1000]);

        let p98 = SampleParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.98,
            seed: 1,
            ..Default::default()
        };
        let mut seen = [0usize; 4096];
        for _ in 0..1000 {
            let t = sample_token(&logits, &p98, &mut sc, &mut rng) as usize;
            seen[t] += 1;
        }
        assert_eq!(seen[3] + seen[1000] + seen[4095], 1000);
        assert!(seen[4095] > 20, "third token should be sampled when top_p=0.98");

        // top_p == 0 collapses to argmax.
        let p0 = SampleParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 0.0,
            seed: 1,
            ..Default::default()
        };
        for _ in 0..20 {
            assert_eq!(sample_token(&logits, &p0, &mut sc, &mut rng), 3);
        }
    }

    #[test]
    fn temperature_changes_distribution() {
        let logits = [1.0f32, 0.5, 0.0, -0.5];
        let mut sc = SamplingScratch::new(logits.len());
        let cold = SampleParams {
            temperature: 0.05,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            ..Default::default()
        };
        let hot = SampleParams {
            temperature: 2.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            ..Default::default()
        };
        let mut rng1 = Rng::new(5);
        let mut rng2 = Rng::new(5);
        let mut cold_non_top = 0;
        let mut hot_non_top = 0;
        for _ in 0..500 {
            if sample_token(&logits, &cold, &mut sc, &mut rng1) != 0 {
                cold_non_top += 1;
            }
            if sample_token(&logits, &hot, &mut sc, &mut rng2) != 0 {
                hot_non_top += 1;
            }
        }
        assert!(cold_non_top < 20, "cold sampler too random: {cold_non_top}");
        assert!(hot_non_top > cold_non_top + 50, "hot sampler should be more random");
    }

    #[test]
    fn history_penalties_shift_argmax() {
        let logits = [2.0f32, 1.8, 1.5, 0.5];
        let mut sc = SamplingScratch::new(logits.len());
        let mut rng = Rng::new(1);
        let p = SampleParams {
            temperature: 0.0,
            repeat_penalty: 2.0,
            repeat_last_n: 3,
            presence_penalty: 0.5,
            frequency_penalty: 0.25,
            ..Default::default()
        };
        // With history [0, 0, 1]: token 0 -> 2.0/2 - 0.5 - 2*0.25 = 0.0,
        // token 1 -> 1.8/2 - 0.5 - 0.25 = 0.15, token 2 stays 1.5.
        let hist = [0u32, 0, 1];
        assert_eq!(sample_token_with_history(&logits, &hist, &p, &mut sc, &mut rng), 2);

        // Window of 1 considers only the last history token (1), so the
        // unpenalized token 0 wins again.
        let p_one = SampleParams { repeat_last_n: 1, ..p.clone() };
        assert_eq!(sample_token_with_history(&logits, &hist, &p_one, &mut sc, &mut rng), 0);

        // repeat_last_n = 0 disables all penalties.
        let p_off = SampleParams { repeat_last_n: 0, ..p.clone() };
        assert_eq!(sample_token_with_history(&logits, &hist, &p_off, &mut sc, &mut rng), 0);

        // Negative logits are multiplied by repeat_penalty.
        let neg = [-1.2f32, -2.0];
        let p_rep = SampleParams {
            temperature: 0.0,
            repeat_penalty: 2.0,
            repeat_last_n: 4,
            ..Default::default()
        };
        let hist2 = [0u32; 4];
        // token 0: -1.2 * 2 = -2.4 < -2.0 -> token 1 wins.
        assert_eq!(sample_token_with_history(&neg, &hist2, &p_rep, &mut sc, &mut rng), 1);
    }

    #[test]
    fn min_p_filters_relative_to_max_probability() {
        // Softmax probabilities ~= [0.665, 0.245, 0.090].
        let logits = [2.0f32, 1.0, 0.0];
        let mut sc = SamplingScratch::new(3);
        let mut rng = Rng::new(11);
        let p = SampleParams {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.2,
            ..Default::default()
        };
        let mut seen = [0usize; 3];
        for _ in 0..1000 {
            seen[sample_token(&logits, &p, &mut sc, &mut rng) as usize] += 1;
        }
        assert!(seen[2] == 0, "min_p=0.2 must drop the 0.09-prob token");
        assert!(seen[0] > 0 && seen[1] > 0);

        let p_high = SampleParams { min_p: 0.5, ..p };
        for _ in 0..50 {
            assert_eq!(sample_token(&logits, &p_high, &mut sc, &mut rng), 0);
        }
    }
}
