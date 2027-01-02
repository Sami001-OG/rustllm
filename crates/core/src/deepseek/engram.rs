//! DeepSeek Engram derivations ported from pinned `inference/engram.py`
//! (deepseek-ai/DeepSeek-V4.1-Flash-1214 revision
//! `1589ebaad349c28fa53ee02584ff0b48c1728522`, engram.py sha256
//! `11f35ecbead8150c35aa002b3d180ef290b05a25afe883a11884f94d476d3897`).
//!
//! Exact ports (verified byte-for-byte against NumPy golden vectors in
//! `docs/deepseek/fixtures/engram_numpy_vectors.json` and
//! `crates/core/tests/deepseek_engram.rs`):
//!
//! * [`engram_hash_multipliers`] — `compute_hash_multipliers` for the
//!   `np.random.default_rng(10007 * layer_id).integers(0, bound,
//!   (max_ngram_size,), dtype=int64)` stream, where
//!   `bound = max(1, (i64::MAX // compressed_vocab_size) // 2)` and each
//!   value is `v * 2 + 1`. This ports NumPy's `SeedSequence(seed)` pool
//!   mixing, the `generate_state(4, uint64)` PCG64 seeding, PCG64 XSL-RR
//!   128/64 output and the `Generator.integers` Lemire rejection paths
//!   (buffered 32-bit, 64-bit, `rng == 0`, `rng == u64::MAX`).
//!
//! Partially ported (documented subset — the Rust std library has no
//! Unicode normalization tables and rustllm does not link the `tokenizers`
//! crate):
//!
//! * [`build_compressed_token_map`] — `build_compressed_token_map` with the
//!   normalizer pipeline `NFKC -> NFD -> StripAccents -> Lowercase ->
//!   replace [ \t\r\n]+ with " " -> replace a lone " " with U+E000 ->
//!   strip whitespace -> replace U+E000 with " "`. Implemented subset: ASCII
//!   fullwidth forms (`U+FF01..=U+FF5E`), the NFKC space characters
//!   (`U+00A0`, `U+2000..=U+200A`, `U+202F`, `U+205F`, `U+3000`), precomposed
//!   Latin-1 Supplement / Latin Extended-A/B / Latin Extended Additional
//!   letters whose NFD form is one ASCII base letter plus combining marks
//!   (folded to that base), combining diacritical marks `U+0300..=U+036F`
//!   dropped, and Unicode lowercase via `char::to_lowercase`.
//!   **Remaining gap:** full Unicode NFKC/NFD compatibility and canonical
//!   decomposition tables are NOT implemented (ligatures such as `ﬁ`, super/
//!   subscripts, circled forms, Greek/Cyrillic accents, Hangul, CJK
//!   compatibility, canonical reordering and locale-specific casing differ),
//!   and the real checkpoint's `tokenizer.json` is not loadable by the
//!   GGUF-only `rustllm-tokenizer` crate, so a real run must supply per-token
//!   decoded bytes from a tokenizer with the same vocabulary. A token whose
//!   decoded text contains U+FFFD (a partial UTF-8 byte token) is keyed by
//!   its raw bytes (equivalent to `engram.py`'s `id_to_token` fallback
//!   because vocabulary entries are unique) and stored in a separate key
//!   variant so raw keys can never collide with normalized text keys.

use std::collections::HashMap;

const DEFAULT_POOL_SIZE: usize = 4;
const INIT_A: u32 = 0x43b0_d7e5;
const MULT_A: u32 = 0x931e_8875;
const INIT_B: u32 = 0x8b51_f9dd;
const MULT_B: u32 = 0x58f3_8ded;
const MIX_MULT_L: u32 = 0xca01_f9dd;
const MIX_MULT_R: u32 = 0x4973_f715;
const XSHIFT: u32 = 16;

const PCG64_MULT: u128 =
    ((2_549_297_995_355_413_924u128) << 64) | 4_865_540_595_714_422_341u128;

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut v = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(MULT_A);
    v = v.wrapping_mul(*hash_const);
    v ^= v >> XSHIFT;
    v
}

fn mix(x: u32, y: u32) -> u32 {
    let mut result = MIX_MULT_L
        .wrapping_mul(x)
        .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
    result ^= result >> XSHIFT;
    result
}

/// NumPy-compatible `PCG64` seeded through `SeedSequence(seed)`.
#[derive(Clone, Debug)]
pub struct Pcg64 {
    state: u128,
    inc: u128,
    has_uint32: bool,
    uinteger: u32,
}

impl Pcg64 {
    /// Exact `np.random.PCG64(seed)` / `np.random.default_rng(seed)` for a
    /// non-negative integer seed: `SeedSequence(seed)` pool mixing, then
    /// `generate_state(4, uint64)` (8 little-endian uint32 words read
    /// cyclically from the pool), then `pcg64_set_seed`.
    pub fn from_seed(seed: u64) -> Self {
        // _coerce_to_uint32_array: low words first; seed 0 is [0].
        let mut entropy: Vec<u32> = Vec::new();
        let mut n = seed;
        if n == 0 {
            entropy.push(0);
        }
        while n > 0 {
            entropy.push((n & 0xffff_ffff) as u32);
            n >>= 32;
        }
        let mut mixer = [0u32; DEFAULT_POOL_SIZE];
        let mut hash_const = INIT_A;
        for (i, slot) in mixer.iter_mut().enumerate() {
            let e = entropy.get(i).copied().unwrap_or(0);
            *slot = hashmix(e, &mut hash_const);
        }
        for i_src in 0..DEFAULT_POOL_SIZE {
            for i_dst in 0..DEFAULT_POOL_SIZE {
                if i_src != i_dst {
                    let h = hashmix(mixer[i_src], &mut hash_const);
                    mixer[i_dst] = mix(mixer[i_dst], h);
                }
            }
        }
        for &e in entropy.iter().skip(DEFAULT_POOL_SIZE) {
            for slot in mixer.iter_mut() {
                let h = hashmix(e, &mut hash_const);
                *slot = mix(*slot, h);
            }
        }
        // SeedSequence.generate_state(4, uint64): 8 uint32 words.
        let mut words = [0u32; 8];
        let mut hc = INIT_B;
        for (i, w) in words.iter_mut().enumerate() {
            let mut data_val = mixer[i % DEFAULT_POOL_SIZE];
            data_val ^= hc;
            hc = hc.wrapping_mul(MULT_B);
            data_val = data_val.wrapping_mul(hc);
            data_val ^= data_val >> XSHIFT;
            *w = data_val;
        }
        let mut u64s = [0u64; 4];
        for i in 0..4 {
            u64s[i] = (words[2 * i] as u64) | ((words[2 * i + 1] as u64) << 32);
        }
        let initstate = ((u64s[0] as u128) << 64) | u64s[1] as u128;
        let initseq = ((u64s[2] as u128) << 64) | u64s[3] as u128;
        let mut rng = Pcg64 {
            state: 0,
            inc: (initseq << 1) | 1,
            has_uint32: false,
            uinteger: 0,
        };
        rng.step();
        rng.state = rng.state.wrapping_add(initstate);
        rng.step();
        rng
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(PCG64_MULT).wrapping_add(self.inc);
    }

    /// `pcg64_next64`: step, then XSL-RR 128/64 output.
    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        (hi ^ lo).rotate_right((hi >> 58) as u32)
    }

    /// `pcg64_next32`: low 32 bits of a 64-bit draw, with the high 32 bits
    /// buffered for the following call.
    pub fn next_u32(&mut self) -> u32 {
        if self.has_uint32 {
            self.has_uint32 = false;
            return self.uinteger;
        }
        let next = self.next_u64();
        self.has_uint32 = true;
        self.uinteger = (next >> 32) as u32;
        (next & 0xffff_ffff) as u32
    }
}

fn bounded_lemire_nonzero_u32(rng: &mut Pcg64, rng_val: u32) -> u32 {
    // rng_val != u32::MAX (handled by the caller), so rng_excl <= u32::MAX.
    let rng_excl = rng_val as u64 + 1;
    loop {
        let x = rng.next_u32() as u64;
        let m = x * rng_excl;
        let leftover = (m & 0xffff_ffff) as u32;
        if leftover < rng_excl as u32 {
            let threshold = ((u32::MAX - rng_val) % rng_excl as u32) as u32;
            if leftover < threshold {
                continue;
            }
        }
        return (m >> 32) as u32;
    }
}

fn bounded_lemire_nonzero_u64(rng: &mut Pcg64, rng_val: u64) -> u64 {
    // rng_val != u64::MAX (handled by the caller), so rng_val + 1 fits.
    let rng_excl = rng_val + 1;
    loop {
        let x = rng.next_u64() as u128;
        let m = x * rng_excl as u128;
        let leftover = m as u64;
        if leftover >= rng_excl {
            return (m >> 64) as u64;
        }
        let threshold = (u64::MAX - rng_val) % rng_excl;
        if leftover >= threshold {
            return (m >> 64) as u64;
        }
    }
}

/// `Generator.integers(0, high, size = out.len(), dtype = int64)` with
/// `endpoint = false` on PCG64 (`use_masked = false`, Lemire's method).
/// Values are in `[0, high)` and fit in a non-negative `i64` when
/// `high <= i64::MAX as u64 + 1`.
pub fn integers_below(rng: &mut Pcg64, high: u64, out: &mut [i64]) {
    if high <= 1 {
        out.fill(0);
        return;
    }
    // The internal generator works on the closed interval [0, high - 1].
    let rng_val = high - 1;
    if rng_val <= 0xffff_ffff {
        if rng_val == 0xffff_ffff {
            for slot in out.iter_mut() {
                *slot = rng.next_u32() as i64;
            }
        } else {
            let rng32 = rng_val as u32;
            for slot in out.iter_mut() {
                *slot = bounded_lemire_nonzero_u32(rng, rng32) as i64;
            }
        }
    } else if rng_val == u64::MAX {
        for slot in out.iter_mut() {
            *slot = rng.next_u64() as i64;
        }
    } else {
        for slot in out.iter_mut() {
            *slot = bounded_lemire_nonzero_u64(rng, rng_val) as i64;
        }
    }
}

/// Compute the per-(layer, lookback) Engram hash multipliers exactly as the
/// pinned `engram.py` `compute_hash_multipliers` (NumPy PCG64). The returned
/// vector is `[num_engram_layers * max_ngram_size]`, values `v * 2 + 1`.
pub fn engram_hash_multipliers(
    layer_ids: &[usize],
    max_ngram_size: usize,
    compressed_vocab_size: u64,
) -> Result<Vec<i64>, String> {
    if compressed_vocab_size == 0 {
        return Err("engram_compressed_vocab_size must be positive".into());
    }
    let mut bound = ((i64::MAX as u64) / compressed_vocab_size) / 2;
    if bound == 0 {
        bound = 1;
    }
    let mut out = Vec::with_capacity(layer_ids.len() * max_ngram_size);
    let mut values = vec![0i64; max_ngram_size];
    for &layer in layer_ids {
        let layer_u64 = u64::try_from(layer).map_err(|_| "engram layer id too large".to_string())?;
        let seed = 10007u64
            .checked_mul(layer_u64)
            .ok_or_else(|| "engram layer seed overflow".to_string())?;
        let mut rng = Pcg64::from_seed(seed);
        integers_below(&mut rng, bound, &mut values);
        for &v in &values {
            out.push(v * 2 + 1);
        }
    }
    Ok(out)
}

/// Fold a precomposed Latin letter (Latin-1 Supplement, Latin Extended-A/B
/// and Latin Extended Additional) whose NFD decomposition is one ASCII base
/// letter plus combining marks down to that base letter, i.e.
/// `StripAccents(NFD(c))`.
fn fold_accented_latin(c: char) -> char {
    match c {
'\u{00C0}' | '\u{00C1}' | '\u{00C2}' | '\u{00C3}' | '\u{00C4}' | '\u{00C5}' | '\u{0100}' | '\u{0102}' | '\u{0104}' | '\u{01CD}' | '\u{01DE}' | '\u{01E0}' | '\u{01FA}' | '\u{0200}' | '\u{0202}' | '\u{0226}' | '\u{1E00}' | '\u{1EA0}' | '\u{1EA2}' | '\u{1EA4}' | '\u{1EA6}' | '\u{1EA8}' | '\u{1EAA}' | '\u{1EAC}' | '\u{1EAE}' | '\u{1EB0}' | '\u{1EB2}' | '\u{1EB4}' | '\u{1EB6}' => 'A',
    '\u{1E02}' | '\u{1E04}' | '\u{1E06}' => 'B',
    '\u{00C7}' | '\u{0106}' | '\u{0108}' | '\u{010A}' | '\u{010C}' | '\u{1E08}' => 'C',
    '\u{010E}' | '\u{1E0A}' | '\u{1E0C}' | '\u{1E0E}' | '\u{1E10}' | '\u{1E12}' => 'D',
    '\u{00C8}' | '\u{00C9}' | '\u{00CA}' | '\u{00CB}' | '\u{0112}' | '\u{0114}' | '\u{0116}' | '\u{0118}' | '\u{011A}' | '\u{0204}' | '\u{0206}' | '\u{0228}' | '\u{1E14}' | '\u{1E16}' | '\u{1E18}' | '\u{1E1A}' | '\u{1E1C}' | '\u{1EB8}' | '\u{1EBA}' | '\u{1EBC}' | '\u{1EBE}' | '\u{1EC0}' | '\u{1EC2}' | '\u{1EC4}' | '\u{1EC6}' => 'E',
    '\u{1E1E}' => 'F',
    '\u{011C}' | '\u{011E}' | '\u{0120}' | '\u{0122}' | '\u{01E6}' | '\u{01F4}' | '\u{1E20}' => 'G',
    '\u{0124}' | '\u{021E}' | '\u{1E22}' | '\u{1E24}' | '\u{1E26}' | '\u{1E28}' | '\u{1E2A}' => 'H',
    '\u{00CC}' | '\u{00CD}' | '\u{00CE}' | '\u{00CF}' | '\u{0128}' | '\u{012A}' | '\u{012C}' | '\u{012E}' | '\u{0130}' | '\u{01CF}' | '\u{0208}' | '\u{020A}' | '\u{1E2C}' | '\u{1E2E}' | '\u{1EC8}' | '\u{1ECA}' => 'I',
    '\u{0134}' => 'J',
    '\u{0136}' | '\u{01E8}' | '\u{1E30}' | '\u{1E32}' | '\u{1E34}' => 'K',
    '\u{0139}' | '\u{013B}' | '\u{013D}' | '\u{1E36}' | '\u{1E38}' | '\u{1E3A}' | '\u{1E3C}' => 'L',
    '\u{1E3E}' | '\u{1E40}' | '\u{1E42}' => 'M',
    '\u{00D1}' | '\u{0143}' | '\u{0145}' | '\u{0147}' | '\u{01F8}' | '\u{1E44}' | '\u{1E46}' | '\u{1E48}' | '\u{1E4A}' => 'N',
    '\u{00D2}' | '\u{00D3}' | '\u{00D4}' | '\u{00D5}' | '\u{00D6}' | '\u{014C}' | '\u{014E}' | '\u{0150}' | '\u{01A0}' | '\u{01D1}' | '\u{01EA}' | '\u{01EC}' | '\u{020C}' | '\u{020E}' | '\u{022A}' | '\u{022C}' | '\u{022E}' | '\u{0230}' | '\u{1E4C}' | '\u{1E4E}' | '\u{1E50}' | '\u{1E52}' | '\u{1ECC}' | '\u{1ECE}' | '\u{1ED0}' | '\u{1ED2}' | '\u{1ED4}' | '\u{1ED6}' | '\u{1ED8}' | '\u{1EDA}' | '\u{1EDC}' | '\u{1EDE}' | '\u{1EE0}' | '\u{1EE2}' => 'O',
    '\u{1E54}' | '\u{1E56}' => 'P',
    '\u{0154}' | '\u{0156}' | '\u{0158}' | '\u{0210}' | '\u{0212}' | '\u{1E58}' | '\u{1E5A}' | '\u{1E5C}' | '\u{1E5E}' => 'R',
    '\u{015A}' | '\u{015C}' | '\u{015E}' | '\u{0160}' | '\u{0218}' | '\u{1E60}' | '\u{1E62}' | '\u{1E64}' | '\u{1E66}' | '\u{1E68}' => 'S',
    '\u{0162}' | '\u{0164}' | '\u{021A}' | '\u{1E6A}' | '\u{1E6C}' | '\u{1E6E}' | '\u{1E70}' => 'T',
    '\u{00D9}' | '\u{00DA}' | '\u{00DB}' | '\u{00DC}' | '\u{0168}' | '\u{016A}' | '\u{016C}' | '\u{016E}' | '\u{0170}' | '\u{0172}' | '\u{01AF}' | '\u{01D3}' | '\u{01D5}' | '\u{01D7}' | '\u{01D9}' | '\u{01DB}' | '\u{0214}' | '\u{0216}' | '\u{1E72}' | '\u{1E74}' | '\u{1E76}' | '\u{1E78}' | '\u{1E7A}' | '\u{1EE4}' | '\u{1EE6}' | '\u{1EE8}' | '\u{1EEA}' | '\u{1EEC}' | '\u{1EEE}' | '\u{1EF0}' => 'U',
    '\u{1E7C}' | '\u{1E7E}' => 'V',
    '\u{0174}' | '\u{1E80}' | '\u{1E82}' | '\u{1E84}' | '\u{1E86}' | '\u{1E88}' => 'W',
    '\u{1E8A}' | '\u{1E8C}' => 'X',
    '\u{00DD}' | '\u{0176}' | '\u{0178}' | '\u{0232}' | '\u{1E8E}' | '\u{1EF2}' | '\u{1EF4}' | '\u{1EF6}' | '\u{1EF8}' => 'Y',
    '\u{0179}' | '\u{017B}' | '\u{017D}' | '\u{1E90}' | '\u{1E92}' | '\u{1E94}' => 'Z',
    '\u{00E0}' | '\u{00E1}' | '\u{00E2}' | '\u{00E3}' | '\u{00E4}' | '\u{00E5}' | '\u{0101}' | '\u{0103}' | '\u{0105}' | '\u{01CE}' | '\u{01DF}' | '\u{01E1}' | '\u{01FB}' | '\u{0201}' | '\u{0203}' | '\u{0227}' | '\u{1E01}' | '\u{1EA1}' | '\u{1EA3}' | '\u{1EA5}' | '\u{1EA7}' | '\u{1EA9}' | '\u{1EAB}' | '\u{1EAD}' | '\u{1EAF}' | '\u{1EB1}' | '\u{1EB3}' | '\u{1EB5}' | '\u{1EB7}' => 'a',
    '\u{1E03}' | '\u{1E05}' | '\u{1E07}' => 'b',
    '\u{00E7}' | '\u{0107}' | '\u{0109}' | '\u{010B}' | '\u{010D}' | '\u{1E09}' => 'c',
    '\u{010F}' | '\u{1E0B}' | '\u{1E0D}' | '\u{1E0F}' | '\u{1E11}' | '\u{1E13}' => 'd',
    '\u{00E8}' | '\u{00E9}' | '\u{00EA}' | '\u{00EB}' | '\u{0113}' | '\u{0115}' | '\u{0117}' | '\u{0119}' | '\u{011B}' | '\u{0205}' | '\u{0207}' | '\u{0229}' | '\u{1E15}' | '\u{1E17}' | '\u{1E19}' | '\u{1E1B}' | '\u{1E1D}' | '\u{1EB9}' | '\u{1EBB}' | '\u{1EBD}' | '\u{1EBF}' | '\u{1EC1}' | '\u{1EC3}' | '\u{1EC5}' | '\u{1EC7}' => 'e',
    '\u{1E1F}' => 'f',
    '\u{011D}' | '\u{011F}' | '\u{0121}' | '\u{0123}' | '\u{01E7}' | '\u{01F5}' | '\u{1E21}' => 'g',
    '\u{0125}' | '\u{021F}' | '\u{1E23}' | '\u{1E25}' | '\u{1E27}' | '\u{1E29}' | '\u{1E2B}' | '\u{1E96}' => 'h',
    '\u{00EC}' | '\u{00ED}' | '\u{00EE}' | '\u{00EF}' | '\u{0129}' | '\u{012B}' | '\u{012D}' | '\u{012F}' | '\u{01D0}' | '\u{0209}' | '\u{020B}' | '\u{1E2D}' | '\u{1E2F}' | '\u{1EC9}' | '\u{1ECB}' => 'i',
    '\u{0135}' | '\u{01F0}' => 'j',
    '\u{0137}' | '\u{01E9}' | '\u{1E31}' | '\u{1E33}' | '\u{1E35}' => 'k',
    '\u{013A}' | '\u{013C}' | '\u{013E}' | '\u{1E37}' | '\u{1E39}' | '\u{1E3B}' | '\u{1E3D}' => 'l',
    '\u{1E3F}' | '\u{1E41}' | '\u{1E43}' => 'm',
    '\u{00F1}' | '\u{0144}' | '\u{0146}' | '\u{0148}' | '\u{01F9}' | '\u{1E45}' | '\u{1E47}' | '\u{1E49}' | '\u{1E4B}' => 'n',
    '\u{00F2}' | '\u{00F3}' | '\u{00F4}' | '\u{00F5}' | '\u{00F6}' | '\u{014D}' | '\u{014F}' | '\u{0151}' | '\u{01A1}' | '\u{01D2}' | '\u{01EB}' | '\u{01ED}' | '\u{020D}' | '\u{020F}' | '\u{022B}' | '\u{022D}' | '\u{022F}' | '\u{0231}' | '\u{1E4D}' | '\u{1E4F}' | '\u{1E51}' | '\u{1E53}' | '\u{1ECD}' | '\u{1ECF}' | '\u{1ED1}' | '\u{1ED3}' | '\u{1ED5}' | '\u{1ED7}' | '\u{1ED9}' | '\u{1EDB}' | '\u{1EDD}' | '\u{1EDF}' | '\u{1EE1}' | '\u{1EE3}' => 'o',
    '\u{1E55}' | '\u{1E57}' => 'p',
    '\u{0155}' | '\u{0157}' | '\u{0159}' | '\u{0211}' | '\u{0213}' | '\u{1E59}' | '\u{1E5B}' | '\u{1E5D}' | '\u{1E5F}' => 'r',
    '\u{015B}' | '\u{015D}' | '\u{015F}' | '\u{0161}' | '\u{0219}' | '\u{1E61}' | '\u{1E63}' | '\u{1E65}' | '\u{1E67}' | '\u{1E69}' => 's',
    '\u{0163}' | '\u{0165}' | '\u{021B}' | '\u{1E6B}' | '\u{1E6D}' | '\u{1E6F}' | '\u{1E71}' | '\u{1E97}' => 't',
    '\u{00F9}' | '\u{00FA}' | '\u{00FB}' | '\u{00FC}' | '\u{0169}' | '\u{016B}' | '\u{016D}' | '\u{016F}' | '\u{0171}' | '\u{0173}' | '\u{01B0}' | '\u{01D4}' | '\u{01D6}' | '\u{01D8}' | '\u{01DA}' | '\u{01DC}' | '\u{0215}' | '\u{0217}' | '\u{1E73}' | '\u{1E75}' | '\u{1E77}' | '\u{1E79}' | '\u{1E7B}' | '\u{1EE5}' | '\u{1EE7}' | '\u{1EE9}' | '\u{1EEB}' | '\u{1EED}' | '\u{1EEF}' | '\u{1EF1}' => 'u',
    '\u{1E7D}' | '\u{1E7F}' => 'v',
    '\u{0175}' | '\u{1E81}' | '\u{1E83}' | '\u{1E85}' | '\u{1E87}' | '\u{1E89}' | '\u{1E98}' => 'w',
    '\u{1E8B}' | '\u{1E8D}' => 'x',
    '\u{00FD}' | '\u{00FF}' | '\u{0177}' | '\u{0233}' | '\u{1E8F}' | '\u{1E99}' | '\u{1EF3}' | '\u{1EF5}' | '\u{1EF7}' | '\u{1EF9}' => 'y',
    '\u{017A}' | '\u{017C}' | '\u{017E}' | '\u{1E91}' | '\u{1E93}' | '\u{1E95}' => 'z',
        other => other,
    }
}

/// Normalize one token's decoded text using the pinned `engram.py` normalizer
/// pipeline, restricted to the std-only subset documented at the module
/// level. Returns the normalized key; an empty result means the caller should
/// fall back to the original token text.
pub fn normalize_token_text(text: &str) -> String {
    const SENTINEL: char = '\u{E000}';
    // NFKC + NFD + StripAccents (folded into one per-char mapping).
    let mut stage = String::with_capacity(text.len());
    for c in text.chars() {
        if ('\u{FF01}'..='\u{FF5E}').contains(&c) {
            stage.push(char::from_u32(c as u32 - 0xFEE0).unwrap());
        } else if matches!(
            c,
            '\u{00A0}'
                | '\u{2000}'..='\u{200A}'
                | '\u{202F}'
                | '\u{205F}'
                | '\u{3000}'
        ) {
            stage.push(' ');
        } else if ('\u{0300}'..='\u{036F}').contains(&c) {
            // combining diacritical mark (NFD output) stripped by StripAccents
        } else {
            stage.push(fold_accented_latin(c));
        }
    }
    // Lowercase.
    let mut lower = String::with_capacity(stage.len());
    for c in stage.chars() {
        for lc in c.to_lowercase() {
            lower.push(lc);
        }
    }
    // Replace [ \t\r\n]+ with a single space.
    let mut collapsed = String::with_capacity(lower.len());
    let mut in_ws = false;
    for c in lower.chars() {
        if matches!(c, ' ' | '\t' | '\r' | '\n') {
            if !in_ws {
                collapsed.push(' ');
                in_ws = true;
            }
        } else {
            collapsed.push(c);
            in_ws = false;
        }
    }
    // Replace ^ $ (the whole string is exactly one space) with the sentinel.
    let mut key = if collapsed == " " {
        SENTINEL.to_string()
    } else {
        collapsed
    };
    // Strip: trim leading/trailing whitespace.
    let trimmed = key.trim_matches(|c: char| c.is_whitespace());
    if trimmed.len() != key.len() {
        key = trimmed.to_string();
    }
    // Replace the sentinel back with a space.
    if key.contains(SENTINEL) {
        key = key.replace(SENTINEL, " ");
    }
    key
}

#[derive(Hash, PartialEq, Eq)]
enum TokenKey {
    /// Normalized token text (or the original text when normalization is empty).
    Text(String),
    /// Raw bytes of a partial UTF-8 byte token (`engram.py` keys these by
    /// `id_to_token`; vocabulary entries are unique so raw bytes identify them
    /// and a separate variant prevents collisions with normalized text).
    Raw(Vec<u8>),
}

/// Pinned `engram.py` `build_compressed_token_map` over per-token decoded
/// bytes (`tokens[i]` = raw decoded bytes of token id `i`). Returns
/// `(lookup, compressed_vocab_size)` where lookup maps each token id onto a
/// dense compressed id assigned in first-appearance order.
pub fn build_compressed_token_map(tokens: &[&[u8]]) -> (Vec<i64>, usize) {
    let mut key_to_new: HashMap<TokenKey, i64> = HashMap::new();
    let mut lookup = Vec::with_capacity(tokens.len());
    for bytes in tokens {
        let text = String::from_utf8_lossy(bytes);
        let key = if text.contains('\u{FFFD}') {
            TokenKey::Raw(bytes.to_vec())
        } else {
            let normalized = normalize_token_text(&text);
            TokenKey::Text(if normalized.is_empty() {
                text.into_owned()
            } else {
                normalized
            })
        };
        let next = key_to_new.len() as i64;
        let new_id = *key_to_new.entry(key).or_insert(next);
        lookup.push(new_id);
    }
    (lookup, key_to_new.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_map_collapses_case_accents_and_whitespace_like_engram_py() {
        let tokens: Vec<&[u8]> = vec![
            b" The", b"the", b"THE", b" the", b" other", b"caf\xc3\xa9", b"CAFE", b"Cafe",
            b" ", b"", b" \t\r\n ", "\u{3000}".as_bytes(), b"\xC3\xA9", "e\u{0301}".as_bytes(),
        ];
        let (map, size) = build_compressed_token_map(&tokens);
        assert_eq!(map.len(), tokens.len());
        // " The", "the", "THE", " the" -> one compressed id (first: " The" -> 0).
        assert_eq!(map[0], 0);
        assert_eq!(map[1], 0);
        assert_eq!(map[2], 0);
        assert_eq!(map[3], 0);
        // " other" is a new id.
        assert_eq!(map[4], 1);
        // café (NFD+strip accents), CAFE and Cafe all lower to "cafe".
        assert_eq!(map[5], 2);
        assert_eq!(map[6], 2);
        assert_eq!(map[7], 2);
        // A lone space survives the sentinel instead of collapsing to "".
        assert_eq!(map[8], 3);
        assert_ne!(map[8], map[9]);
        // " \t\r\n " collapses to a single space, same key as " ".
        assert_eq!(map[10], 3);
        // Ideographic space folds to a space through NFKC: same key as " ".
        assert_eq!(map[11], 3);
        // U+00E9 and "e" + combining acute both fold to "e".
        assert_eq!(map[12], map[13]);
        assert_ne!(map[12], map[1]);
        // Dense ids assigned in first-appearance order.
        assert!(map.iter().all(|&v| v >= 0 && (v as usize) < size));
        for (i, &v) in map.iter().enumerate() {
            let first = map.iter().position(|&x| x == v).unwrap();
            assert!(first <= i, "id {v} first appeared after index {i}");
        }
        assert_eq!(map[12], 5, "e/é share a new id after the five earlier keys");
        assert_eq!(size, 6);
    }

    #[test]
    fn token_map_keys_partial_utf8_tokens_uniquely_by_raw_bytes() {
        // 0xC3 and 0xA9 are partial UTF-8 byte tokens; both decode with U+FFFD.
        let tokens: Vec<&[u8]> = vec![b"\xC3", b"\xA9", b"a", b"\xC3", b"\x80"];
        let (map, size) = build_compressed_token_map(&tokens);
        assert_eq!(map[0], 0);
        assert_ne!(map[0], map[1]);
        assert_ne!(map[2], map[0]);
        assert_eq!(map[0], map[3], "identical raw bytes map together");
        assert_ne!(map[0], map[4]);
        assert_eq!(size, 4);
    }

    #[test]
    fn token_map_empty_normalization_falls_back_to_original_text() {
        // A lone combining mark normalizes to the empty string; engram.py
        // then keys the token by its original text instead of the empty key.
        assert_eq!(normalize_token_text("\u{0301}"), String::new());
        let tokens: Vec<&[u8]> = vec![b"\xCC\x81", b"", b"\xCC\x81", b"a"];
        let (map, size) = build_compressed_token_map(&tokens);
        assert_eq!(map[0], 0);
        assert_ne!(map[0], map[1], "empty normalization must not merge with empty text");
        assert_eq!(map[0], map[2], "identical texts map together");
        assert_eq!(map[3], 2);
        assert_eq!(size, 3);
        // Single-whitespace tokens keep the sentinel-derived " " key.
        assert_eq!(normalize_token_text("  "), " ".to_string());
        assert_eq!(normalize_token_text(""), String::new());
        // Documented gap: NFKC ligature folding is not implemented.
        assert_ne!(normalize_token_text("\u{FB01}"), normalize_token_text("fi"));
    }

    #[test]
    fn multiplier_derivation_rejects_zero_vocab_and_small_bound() {
        assert!(engram_hash_multipliers(&[1], 3, 0).is_err());
        // vocab huge -> bound clamps to 1 -> values 0 -> multipliers all 1.
        let m = engram_hash_multipliers(&[1, 14], 3, 4_000_000_000_000_000_000).unwrap();
        assert_eq!(m, vec![1; 6]);
    }
}
