//! Incremental UTF-8 detokenization with stop-sequence handling.
//!
//! Raw token bytes are appended to a small holdback buffer. Bytes are emitted
//! as soon as it is safe: the buffer always retains `max_stop_len - 1` trailing
//! bytes so a stop sequence split across token boundaries is still detected,
//! and incomplete multi-byte UTF-8 sequences are held until completed.

pub struct StopStream {
    pending: Vec<u8>,
    stops: Vec<Vec<u8>>,
    max_stop: usize,
    stopped: bool,
}

impl StopStream {
    pub fn new<I, S>(stops: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<[u8]>,
    {
        let stops: Vec<Vec<u8>> = stops
            .into_iter()
            .map(|s| s.as_ref().to_vec())
            .filter(|s| !s.is_empty())
            .collect();
        let max_stop = stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            pending: Vec::with_capacity(max_stop + 64),
            stops,
            max_stop,
            stopped: false,
        }
    }

    #[allow(dead_code)]
    #[inline]
    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    fn find_stop(&self) -> Option<usize> {
        let mut best: Option<usize> = None;
        for s in &self.stops {
            if s.len() > self.pending.len() {
                continue;
            }
            if let Some(pos) = self
                .pending
                .windows(s.len())
                .position(|w| w == s.as_slice())
            {
                best = Some(match best {
                    Some(b) => b.min(pos),
                    None => pos,
                });
            }
        }
        best
    }

    /// Feed raw token bytes. Returns `(emit_text, stop_hit)`.
    pub fn feed(&mut self, bytes: &[u8]) -> (String, bool) {
        if self.stopped {
            return (String::new(), true);
        }
        self.pending.extend_from_slice(bytes);

        if let Some(pos) = self.find_stop() {
            let out = String::from_utf8_lossy(&self.pending[..pos]).into_owned();
            self.pending.clear();
            self.stopped = true;
            return (out, true);
        }

        let hold = self.max_stop.saturating_sub(1);
        if self.pending.len() <= hold {
            return (String::new(), false);
        }
        let safe = self.pending.len() - hold;
        let (out, consume) = match std::str::from_utf8(&self.pending[..safe]) {
            Ok(s) => (s.to_string(), safe),
            Err(e) if e.error_len().is_none() => {
                let valid = e.valid_up_to();
                let s = std::str::from_utf8(&self.pending[..valid]).unwrap_or("").to_string();
                (s, valid)
            }
            Err(_) => {
                // Invalid UTF-8 inside generated output (rare): replace lossily
                // and consume the safe prefix so decoding never stalls.
                (String::from_utf8_lossy(&self.pending[..safe]).into_owned(), safe)
            }
        };
        if consume > 0 {
            self.pending.drain(..consume);
        }
        (out, false)
    }

    /// Flush any remaining buffered text when generation ends normally.
    pub fn finish(&mut self) -> String {
        if self.stopped {
            self.pending.clear();
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_without_stops_and_handles_utf8_split() {
        let mut s = StopStream::new(Vec::<&str>::new());
        let euro = "€".as_bytes(); // 3 bytes
        let (a, stop) = s.feed(&euro[..2]);
        assert!(!stop && a.is_empty());
        let (b, stop) = s.feed(&euro[2..]);
        assert!(!stop && b == "€");
        let (c, _) = s.feed(b" hi");
        assert_eq!(c, " hi");
        assert_eq!(s.finish(), "");
    }

    #[test]
    fn detects_stop_across_tokens_and_holds_back() {
        let mut s = StopStream::new(["END"]);
        // max_stop=3, hold=2. "hello" emits "hel" (holds "lo").
        let (a, stop) = s.feed(b"hello");
        assert!(!stop);
        assert_eq!(a, "hel");
        let (b, stop) = s.feed(b" world");
        assert!(!stop);
        assert_eq!(b, "lo wor");
        let (c, stop) = s.feed(b"rld");
        assert!(!stop);
        // pending "ld" + "rld" -> safe prefix "ldr", holds "ld"
        assert_eq!(c, "ldr");
        let (d, stop) = s.feed(b"E");
        assert!(!stop);
        assert_eq!(d, "l");
        // pending "dE" + "ND" contains "END" starting at index 1 -> emits "d" and stops
        let (e, stop) = s.feed(b"ND");
        assert!(stop);
        assert_eq!(e, "d");
        assert!(s.is_stopped());
        let (f, stop) = s.feed(b"more");
        assert!(stop && f.is_empty());
        assert_eq!(s.finish(), "");
    }

    #[test]
    fn stop_emits_prefix_before_sequence() {
        let mut s = StopStream::new(["\nUser:"]);
        // hold = 5 bytes; first feed emits the first 3 bytes.
        let (a, stop) = s.feed(b"Hello\nUs");
        assert!(!stop);
        assert_eq!(a, "Hel");
        let (b, stop) = s.feed(b"er: next");
        assert!(stop);
        assert_eq!(b, "lo");
        assert_eq!(s.finish(), "");
    }

    #[test]
    fn raw_stop_in_single_feed() {
        let mut s = StopStream::new(["STOP"]);
        let (a, stop) = s.feed(b"abcSTOPdef");
        assert!(stop);
        assert_eq!(a, "abc");
    }
}
