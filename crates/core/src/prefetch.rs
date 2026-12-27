//! Background mmap prefetch worker for MoE expert weights.
//!
//! A single pre-allocated ring buffer feeds a lightweight worker thread that
//! issues `madvise(MADV_WILLNEED)` (Unix) for expert gate/up/down ranges while
//! the main thread routes/computes. Enqueueing uses only mutex-protected
//! pre-allocated storage, so decode performs zero heap allocations. On
//! non-Unix targets `enqueue` is a no-op (returns false) and callers fall back
//! to the platform's synchronous advice path.

use crate::error::CoreError;

#[cfg(unix)]
const QUEUE_CAP: usize = 256;

#[cfg(unix)]
struct Shared {
    region_base: usize,
    region_len: usize,
    state: std::sync::Mutex<State>,
    cv: std::sync::Condvar,
}

#[cfg(unix)]
struct State {
    queue: Vec<(usize, usize)>,
    head: usize,
    tail: usize,
    count: usize,
    shutdown: bool,
}

pub struct MmapPrefetcher {
    #[cfg(unix)]
    shared: Option<std::sync::Arc<Shared>>,
    #[cfg(unix)]
    handle: Option<std::thread::JoinHandle<()>>,
}

impl MmapPrefetcher {
    /// Create a disabled prefetcher (used for dense models and non-Unix).
    pub fn disabled() -> Self {
        Self {
            #[cfg(unix)]
            shared: None,
            #[cfg(unix)]
            handle: None,
        }
    }

    /// Start the background worker for a mapping at `base` with length `len`.
    #[cfg(unix)]
    pub fn new(base: usize, len: usize) -> Result<Self, CoreError> {
        if base == 0 || len == 0 {
            return Ok(Self::disabled());
        }
        let state = State {
            queue: vec![(0, 0); QUEUE_CAP],
            head: 0,
            tail: 0,
            count: 0,
            shutdown: false,
        };
        let shared = std::sync::Arc::new(Shared {
            region_base: base,
            region_len: len,
            state: std::sync::Mutex::new(state),
            cv: std::sync::Condvar::new(),
        });
        let worker_shared = shared.clone();
        let handle = std::thread::Builder::new()
            .name("rustllm-prefetch".into())
            .spawn(move || worker_loop(worker_shared))
            .map_err(|e| CoreError::Config(format!("failed to spawn mmap prefetch thread: {e}")))?;
        Ok(Self {
            shared: Some(shared),
            handle: Some(handle),
        })
    }

    #[cfg(not(unix))]
    pub fn new(_base: usize, _len: usize) -> Result<Self, CoreError> {
        Ok(Self::disabled())
    }

    /// Queue an absolute `[offset, offset + len)` range for readahead.
    /// Returns false when the prefetcher is disabled or the queue is full.
    #[inline]
    pub fn enqueue(&self, offset: usize, len: usize) -> bool {
        #[cfg(unix)]
        {
            let Some(shared) = &self.shared else {
                return false;
            };
            if len == 0 {
                return false;
            }
            let Ok(mut st) = shared.state.lock() else {
                return false;
            };
            if st.shutdown || st.count >= QUEUE_CAP {
                return false;
            }
            let end = shared.region_len;
            if offset >= end || offset.checked_add(len).is_none_or(|e| e > end) {
                return false;
            }
            let tail = st.tail;
            st.queue[tail] = (offset, len);
            st.tail = (tail + 1) % QUEUE_CAP;
            st.count += 1;
            shared.cv.notify_one();
            true
        }
        #[cfg(not(unix))]
        {
            let _ = (offset, len);
            false
        }
    }

    #[cfg(unix)]
    pub fn is_active(&self) -> bool {
        self.shared.is_some()
    }
    #[cfg(not(unix))]
    pub fn is_active(&self) -> bool {
        false
    }
}

#[cfg(unix)]
impl Drop for MmapPrefetcher {
    fn drop(&mut self) {
        if let Some(shared) = &self.shared {
            if let Ok(mut st) = shared.state.lock() {
                st.shutdown = true;
                shared.cv.notify_all();
            }
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

#[cfg(unix)]
fn worker_loop(shared: std::sync::Arc<Shared>) {
    loop {
        let job = {
            let Ok(mut st) = shared.state.lock() else {
                return;
            };
            loop {
                if st.count > 0 {
                    let (off, len) = st.queue[st.head];
                    st.head = (st.head + 1) % QUEUE_CAP;
                    st.count -= 1;
                    break Some((off, len));
                }
                if st.shutdown {
                    break None;
                }
                match shared.cv.wait(st) {
                    Ok(guard) => st = guard,
                    Err(_) => return,
                }
            }
        };
        let Some((off, len)) = job else {
            return;
        };
        // SAFETY: `MmapPrefetcher` is owned by `Engine`, which borrows the
        // `Model`/`GgufFile` mapping for its entire lifetime; `Drop` joins this
        // thread before the engine (and therefore the mapping) can go away.
        // Offsets are validated against the mapping length in `enqueue`.
        unsafe {
            let addr = (shared.region_base + off) as *mut libc::c_void;
            libc::madvise(addr, len, libc::MADV_WILLNEED);
        }
    }
}
