//! Mathematically lossless speculative-decoding helpers shared by the CLI,
//! tests and benchmarks: deterministic n-gram proposal index, greedy logits
//! verification, and exact Leviathan/Chen stochastic verification (both for
//! draft-model distributions and for deterministic n-gram delta proposals).

use crate::error::CoreError;
use crate::sampler::{
    fill_sampling_distribution, sample_from_distribution, sample_residual, Rng, SampleParams,
    SamplingScratch,
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpeculativeStats {
    pub drafted: u64,
    pub accepted: u64,
    pub steps: u64,
    pub emitted: u64,
}

impl SpeculativeStats {
    pub fn accepted_ratio(&self) -> f32 {
        if self.drafted == 0 {
            0.0
        } else {
            self.accepted as f32 / self.drafted as f32
        }
    }
    pub fn mean_accepted_per_step(&self) -> f32 {
        if self.steps == 0 {
            0.0
        } else {
            self.accepted as f32 / self.steps as f32
        }
    }
}

/// Result of one target verification step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VerifyResult {
    /// Number of draft tokens accepted before mismatch (equals `draft.len()`
    /// when all accepted).
    pub accepted: usize,
    /// Total emitted tokens = accepted + 1 (correction or bonus token).
    pub emitted: usize,
}

#[inline]
pub fn argmax_logits(logits: &[f32]) -> u32 {
    let mut best = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &raw) in logits.iter().enumerate() {
        let v = if raw.is_nan() { f32::NEG_INFINITY } else { raw };
        if v > best_v {
            best_v = v;
            best = i as u32;
        }
    }
    if best_v == f32::NEG_INFINITY {
        0
    } else {
        best
    }
}

/// Greedy (--temp 0) verification against precomputed target logits.
///
/// `target_prev` is the target logits for the position of `draft[0]`;
/// `target_after` contains `draft.len() * vocab` logits produced by the
/// batched target forward over the draft tokens. Writes accepted draft tokens
/// followed by the correction (first mismatch) or bonus (all accepted) token
/// into `emitted[..emitted_len]` and returns accepted/emitted counts.
pub fn verify_greedy_logits(
    target_prev: &[f32],
    draft: &[u32],
    target_after: &[f32],
    emitted: &mut [u32],
) -> VerifyResult {
    let vocab = target_prev.len();
    let k = draft.len();
    assert!(vocab > 0);
    assert!(emitted.len() > k);
    if k == 0 {
        emitted[0] = argmax_logits(target_prev);
        return VerifyResult { accepted: 0, emitted: 1 };
    }
    assert_eq!(target_after.len(), k * vocab);
    for i in 0..k {
        let logits = if i == 0 {
            target_prev
        } else {
            &target_after[(i - 1) * vocab..i * vocab]
        };
        let y = argmax_logits(logits);
        if y == draft[i] {
            emitted[i] = draft[i];
        } else {
            emitted[i] = y;
            return VerifyResult { accepted: i, emitted: i + 1 };
        }
    }
    emitted[k] = argmax_logits(&target_after[(k - 1) * vocab..k * vocab]);
    VerifyResult { accepted: k, emitted: k + 1 }
}

fn fill_target_p(
    logits: &[f32],
    history: &[u32],
    params: &SampleParams,
    scratch: &mut SamplingScratch,
    p_buf: &mut [f32],
) {
    let _ = fill_sampling_distribution(
        logits,
        Some(history),
        params,
        scratch,
        p_buf,
    );
}

/// Greedy verification with history penalties (repetition / presence /
/// frequency) applied exactly like `sample_token_with_history` at
/// `temperature = 0`. Deterministic tokens are argmaxes of the penalized logits
/// against the committed+accepted prefix history.
#[allow(clippy::too_many_arguments)]
pub fn verify_greedy_penalized_step(
    target_prev: &[f32],
    draft: &[u32],
    target_after: &[f32],
    params: &SampleParams,
    scratch: &mut SamplingScratch,
    history: &mut Vec<u32>,
    p_buf: &mut [f32],
    emitted: &mut [u32],
) -> Result<VerifyResult, CoreError> {
    let vocab = target_prev.len();
    let k = draft.len();
    assert!(vocab > 0 && p_buf.len() >= vocab && emitted.len() > k);
    if k > 0 && target_after.len() != k * vocab {
        return Err(CoreError::Format("target_after logits shape mismatch".into()));
    }
    let penalties_active = params.repeat_last_n > 0
        && !history.is_empty()
        && ((params.repeat_penalty.is_finite()
            && params.repeat_penalty > 0.0
            && params.repeat_penalty != 1.0)
            || (params.presence_penalty.is_finite() && params.presence_penalty != 0.0)
            || (params.frequency_penalty.is_finite() && params.frequency_penalty != 0.0));
    if !penalties_active {
        let r = verify_greedy_logits(target_prev, draft, target_after, emitted);
        for &tok in emitted[..r.emitted].iter() {
            history.push(tok);
        }
        return Ok(r);
    }
    if k == 0 {
        let fb = fill_sampling_distribution(
            target_prev,
            Some(history),
            params,
            scratch,
            &mut p_buf[..vocab],
        );
        let y = if fb != u32::MAX {
            fb
        } else {
            argmax_logits(&p_buf[..vocab])
        };
        emitted[0] = y;
        history.push(y);
        return Ok(VerifyResult { accepted: 0, emitted: 1 });
    }
    if target_after.len() != k * vocab {
        return Err(CoreError::Format("target_after logits shape mismatch".into()));
    }
    for i in 0..k {
        let logits = if i == 0 {
            target_prev
        } else {
            &target_after[(i - 1) * vocab..i * vocab]
        };
        let fb = fill_sampling_distribution(
            logits,
            Some(history),
            params,
            scratch,
            &mut p_buf[..vocab],
        );
        let y = if fb != u32::MAX {
            fb
        } else {
            argmax_logits(&p_buf[..vocab])
        };
        if y == draft[i] {
            emitted[i] = y;
            history.push(y);
        } else {
            emitted[i] = y;
            history.push(y);
            return Ok(VerifyResult { accepted: i, emitted: i + 1 });
        }
    }
    let fb = fill_sampling_distribution(
        &target_after[(k - 1) * vocab..k * vocab],
        Some(history),
        params,
        scratch,
        &mut p_buf[..vocab],
    );
    let y = if fb != u32::MAX {
        fb
    } else {
        argmax_logits(&p_buf[..vocab])
    };
    emitted[k] = y;
    history.push(y);
    Ok(VerifyResult { accepted: k, emitted: k + 1 })
}

/// Exact stochastic verification for deterministic n-gram proposals (q_i is
/// a point mass at `draft[i]`, so acceptance is `u < p_target[x]` and
/// rejection samples from `p_target` with `x` removed, normalized).
#[allow(clippy::too_many_arguments)]
pub fn verify_ngram_stochastic_step(
    target_prev: &[f32],
    draft: &[u32],
    target_after: &[f32],
    params: &SampleParams,
    scratch: &mut SamplingScratch,
    history: &mut Vec<u32>,
    rng: &mut Rng,
    p_buf: &mut [f32],
    emitted: &mut [u32],
) -> Result<VerifyResult, CoreError> {
    let vocab = target_prev.len();
    let k = draft.len();
    assert!(vocab > 0 && p_buf.len() >= vocab && emitted.len() > k);
    if k == 0 {
        fill_target_p(target_prev, history, params, scratch, p_buf);
        let y = sample_from_distribution(&p_buf[..vocab], rng);
        emitted[0] = y;
        history.push(y);
        return Ok(VerifyResult { accepted: 0, emitted: 1 });
    }
    if target_after.len() != k * vocab {
        return Err(CoreError::Format("target_after logits shape mismatch".into()));
    }
    for i in 0..k {
        let logits = if i == 0 {
            target_prev
        } else {
            &target_after[(i - 1) * vocab..i * vocab]
        };
        fill_target_p(logits, history, params, scratch, p_buf);
        let x = draft[i] as usize;
        let px = if x < vocab { p_buf[x] } else { 0.0 };
        let u = rng.next_f32();
        if u < px {
            emitted[i] = draft[i];
            history.push(draft[i]);
        } else {
            // Residual max(0, p - delta_x) = p with x zeroed, normalized by
            // sample_from_distribution's total-mass normalization.
            if x < vocab {
                p_buf[x] = 0.0;
            }
            let mut total_pos = 0.0f32;
            for &v in p_buf[..vocab].iter() {
                if v > 0.0 {
                    total_pos += v;
                }
            }
            let y = if total_pos > 0.0 {
                sample_from_distribution(&p_buf[..vocab], rng)
            } else {
                // p was a delta at x -> rejection probability was 0; keep x
                // deterministically for numerical safety.
                draft[i]
            };
            emitted[i] = y;
            history.push(y);
            return Ok(VerifyResult { accepted: i, emitted: i + 1 });
        }
    }
    fill_target_p(
        &target_after[(k - 1) * vocab..k * vocab],
        history,
        params,
        scratch,
        p_buf,
    );
    let y = sample_from_distribution(&p_buf[..vocab], rng);
    emitted[k] = y;
    history.push(y);
    Ok(VerifyResult { accepted: k, emitted: k + 1 })
}

/// Exact stochastic verification for draft-model proposals. `q_all` holds
/// `k * vocab` normalized draft distributions (one row per draft step).
#[allow(clippy::too_many_arguments)]
pub fn verify_draft_stochastic_step(
    target_prev: &[f32],
    draft: &[u32],
    q_all: &[f32],
    target_after: &[f32],
    params: &SampleParams,
    scratch: &mut SamplingScratch,
    history: &mut Vec<u32>,
    rng: &mut Rng,
    p_buf: &mut [f32],
    res_buf: &mut [f32],
    emitted: &mut [u32],
) -> Result<VerifyResult, CoreError> {
    let vocab = target_prev.len();
    let k = draft.len();
    assert!(vocab > 0 && p_buf.len() >= vocab && res_buf.len() >= vocab);
    assert!(emitted.len() > k);
    if k == 0 {
        fill_target_p(target_prev, history, params, scratch, p_buf);
        let y = sample_from_distribution(&p_buf[..vocab], rng);
        emitted[0] = y;
        history.push(y);
        return Ok(VerifyResult { accepted: 0, emitted: 1 });
    }
    if target_after.len() != k * vocab || q_all.len() != k * vocab {
        return Err(CoreError::Format("stochastic verify buffer shape mismatch".into()));
    }
    for i in 0..k {
        let logits = if i == 0 {
            target_prev
        } else {
            &target_after[(i - 1) * vocab..i * vocab]
        };
        fill_target_p(logits, history, params, scratch, p_buf);
        let x = draft[i] as usize;
        let q_row = &q_all[i * vocab..(i + 1) * vocab];
        let px = if x < vocab { p_buf[x] } else { 0.0 };
        let qx = if x < vocab { q_row[x] } else { 0.0 };
        let accept = if qx <= 0.0 {
            // q(x)=0 while x was proposed (defensive): p(x)/q(x) -> +inf,
            // so accept whenever p(x) > 0.
            px > 0.0
        } else {
            let ratio = (px / qx).min(1.0);
            rng.next_f32() < ratio
        };
        if accept {
            emitted[i] = draft[i];
            history.push(draft[i]);
        } else {
            let y = sample_residual(&p_buf[..vocab], q_row, res_buf, rng);
            emitted[i] = y;
            history.push(y);
            return Ok(VerifyResult { accepted: i, emitted: i + 1 });
        }
    }
    fill_target_p(
        &target_after[(k - 1) * vocab..k * vocab],
        history,
        params,
        scratch,
        p_buf,
    );
    let y = sample_from_distribution(&p_buf[..vocab], rng);
    emitted[k] = y;
    history.push(y);
    Ok(VerifyResult { accepted: k, emitted: k + 1 })
}

/// Pre-allocated open-addressed n-gram index + token ring for zero-RAM,
/// zero-allocation self-speculation.
pub struct NgramIndex {
    ngram: usize,
    tokens: Vec<u32>,
    keys: Vec<u64>,
    positions: Vec<u32>,
    len: usize,
}

#[inline]
fn hash_ngram(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h ^= h >> 29;
    h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^ h >> 32
}

impl NgramIndex {
    pub fn try_new(capacity: usize, ngram: usize) -> Result<Self, CoreError> {
        if ngram == 0 {
            return Err(CoreError::Config("ngram size must be > 0".into()));
        }
        if capacity <= ngram {
            return Err(CoreError::Config("n-gram history capacity too small".into()));
        }
        let table_len = (capacity.saturating_mul(2)).next_power_of_two().max(16);
        let tokens = crate::error::zeroed_vec(capacity, "n-gram token ring")?;
        let mut keys = Vec::new();
        keys.try_reserve_exact(table_len)
            .map_err(|_| CoreError::Config("failed to reserve n-gram key table".into()))?;
        keys.resize(table_len, u64::MAX);
        let mut positions = Vec::new();
        positions
            .try_reserve_exact(table_len)
            .map_err(|_| CoreError::Config("failed to reserve n-gram positions".into()))?;
        positions.resize(table_len, 0u32);
        Ok(Self {
            ngram,
            tokens,
            keys,
            positions,
            len: 0,
        })
    }

    #[inline]
    pub fn ngram(&self) -> usize {
        self.ngram
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Append one committed token and index the n-gram ending at it.
    /// Table stores the earliest occurrence of each n-gram key.
    pub fn push(&mut self, token: u32) {
        if self.len >= self.tokens.len() {
            return;
        }
        let pos = self.len;
        self.tokens[pos] = token;
        self.len += 1;
        if self.len < self.ngram {
            return;
        }
        let start = self.len - self.ngram;
        let key = hash_ngram(&self.tokens[start..self.len]);
        let mask = self.keys.len() - 1;
        let mut idx = (key as usize) & mask;
        for _ in 0..self.keys.len() {
            if self.keys[idx] == u64::MAX {
                self.keys[idx] = key;
                self.positions[idx] = (self.len - 1) as u32;
                return;
            }
            if self.keys[idx] == key {
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Propose up to `out.len()` continuation tokens after the trailing
    /// n-gram if an earlier matching span exists.
    pub fn propose(&self, out: &mut [u32]) -> usize {
        let n = self.ngram;
        if self.len <= n || out.is_empty() {
            return 0;
        }
        let trail_start = self.len - n;
        let key = hash_ngram(&self.tokens[trail_start..self.len]);
        let mask = self.keys.len() - 1;
        let mut idx = (key as usize) & mask;
        let mut found: Option<usize> = None;
        for _ in 0..self.keys.len() {
            if self.keys[idx] == u64::MAX {
                break;
            }
            if self.keys[idx] == key {
                let end = self.positions[idx] as usize;
                if end + 1 < self.len && end + 1 >= n {
                    let start = end + 1 - n;
                    if self.tokens[start..start + n] == self.tokens[trail_start..self.len] {
                        found = Some(end);
                    }
                }
                break;
            }
            idx = (idx + 1) & mask;
        }
        let Some(end) = found else {
            return 0;
        };
        let avail = self.len - (end + 1);
        let count = avail.min(out.len());
        out[..count].copy_from_slice(&self.tokens[end + 1..end + 1 + count]);
        count
    }
}
