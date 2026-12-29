//! Persistent fork-join thread pool with per-worker spin-then-park waits and
//! zero per-job heap allocation.
//!
//! * The calling thread participates as worker 0.
//! * Jobs are dynamically load-balanced via an atomic task counter, which
//!   naturally compensates for big.LITTLE performance asymmetry.
//! * Each worker briefly spins on an atomic generation counter before parking
//!   on its own condvar, so back-to-back decode matvecs avoid futex latency.
//! * Limited-width jobs (`parallel_for_limited`) only wake workers that
//!   actually participate, avoiding scheduler churn on efficiency cores for
//!   small matrices.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type JobFn = unsafe fn(*const (), usize, usize);

#[derive(Clone, Copy)]
struct Job {
    run: JobFn,
    data: *const (),
    n_tasks: usize,
    active: usize,
}

// SAFETY: the closure captured by a job must be `Sync`, and `parallel_for`
// joins every participating worker before the closure reference expires.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

/// Job payload published by the single caller thread before bumping
/// `generation` and read by active workers after observing the new
/// generation. The caller does not return (or publish another job) until all
/// active workers have incremented `finished`, so the payload remains valid
/// for the whole job without locking.
struct JobCell(std::cell::UnsafeCell<Job>);
// SAFETY: see the publication protocol above; only the caller writes and only
// after a generation bump do workers read.
unsafe impl Send for JobCell {}
unsafe impl Sync for JobCell {}

/// Per-worker parking spot. `sleeping` is an atomic fast-path flag so the
/// caller can avoid touching a parked worker's mutex unless it actually went
/// to sleep.
struct Park {
    sleeping: AtomicBool,
    mutex: Mutex<()>,
    cv: Condvar,
}

struct Shared {
    job: JobCell,
    /// Separate mutex for completion notifications used only when the caller
    /// stops spinning and waits for a straggler.
    done_lock: Mutex<()>,
    done_cv: Condvar,
    caller_sleeping: AtomicBool,
    generation: AtomicU64,
    active: AtomicUsize,
    next_task: AtomicUsize,
    finished: AtomicUsize,
    stop: AtomicBool,
    parks: Vec<Park>,
}

unsafe fn dummy_job(_data: *const (), _id: usize, _task: usize) {}

/// Number of `spin_loop` iterations a worker spins before parking.
const WORKER_SPINS: u32 = 8_000;
/// The caller spins this long for workers to finish before blocking on the
/// condvar. Completion usually arrives well within this window.
const CALLER_SPINS: u32 = 80_000;

unsafe fn run_job<F: Fn(usize, usize) + Sync>(data: *const (), id: usize, task: usize) {
    let f = &*(data as *const F);
    f(id, task);
}

// ---------------------------------------------------------------------------
// big.LITTLE affinity placement (Linux / Android)
// ---------------------------------------------------------------------------

#[cfg(any(target_os = "linux", target_os = "android"))]
mod affinity {
    use std::os::raw::c_int;

    pub const MASK_BITS: usize = 1024;
    pub const MASK_WORDS: usize = MASK_BITS / 64;

    extern "C" {
        fn sched_getaffinity(pid: c_int, cpusetsize: usize, mask: *mut u64) -> c_int;
        fn sched_setaffinity(pid: c_int, cpusetsize: usize, mask: *const u64) -> c_int;
    }

    pub fn get_current() -> Option<[u64; MASK_WORDS]> {
        let mut mask = [0u64; MASK_WORDS];
        let rc = unsafe { sched_getaffinity(0, MASK_BITS / 8, mask.as_mut_ptr()) };
        if rc == 0 { Some(mask) } else { None }
    }

    pub fn set(mask: &[u64; MASK_WORDS]) -> bool {
        unsafe { sched_setaffinity(0, MASK_BITS / 8, mask.as_ptr()) == 0 }
    }

    pub fn set_single(cpu: usize) -> bool {
        if cpu >= MASK_BITS {
            return false;
        }
        let mut mask = [0u64; MASK_WORDS];
        mask[cpu / 64] |= 1u64 << (cpu % 64);
        set(&mask)
    }

    pub fn is_set(mask: &[u64; MASK_WORDS], cpu: usize) -> bool {
        cpu < MASK_BITS && (mask[cpu / 64] & (1u64 << (cpu % 64))) != 0
    }
}

/// Detect a heterogeneous CPU topology and return (ordered CPUs by descending
/// capacity, original calling-thread affinity mask). Returns `None` on
/// homogeneous systems, when capacity information is missing, or in unit tests.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn detect_big_little() -> Option<(Vec<usize>, [u64; affinity::MASK_WORDS])> {
    if cfg!(test) {
        return None;
    }
    let orig = affinity::get_current()?;
    let mut scored: Vec<(u64, usize)> = Vec::new();
    for cpu in 0..affinity::MASK_BITS {
        if !affinity::is_set(&orig, cpu) {
            continue;
        }
        let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity");
        if let Ok(s) = std::fs::read_to_string(&path) {
            if let Ok(cap) = s.trim().parse::<u64>() {
                scored.push((cap, cpu));
            }
        }
    }
    if scored.len() < 2 {
        return None;
    }
    let max = scored.iter().map(|x| x.0).max().unwrap();
    let min = scored.iter().map(|x| x.0).min().unwrap();
    if max == min {
        return None;
    }
    // Performance cores first; stable by CPU id inside equal capacities.
    scored.sort_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    Some((scored.into_iter().map(|x| x.1).collect(), orig))
}

/// Persistent thread pool. `threads` is the total number of participating
/// threads including the caller.
pub struct ThreadPool {
    shared: Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    threads: usize,
    #[cfg(any(target_os = "linux", target_os = "android"))]
    saved_affinity: Option<[u64; affinity::MASK_WORDS]>,
}

impl ThreadPool {
    pub fn new(threads: usize) -> Result<Self, String> {
        let threads = threads.clamp(1, 32);
        let mut parks = Vec::with_capacity(threads);
        for _ in 0..threads {
            parks.push(Park {
                sleeping: AtomicBool::new(false),
                mutex: Mutex::new(()),
                cv: Condvar::new(),
            });
        }
        let shared = Arc::new(Shared {
            job: JobCell(std::cell::UnsafeCell::new(Job {
                run: dummy_job,
                data: core::ptr::null(),
                n_tasks: 0,
                active: 0,
            })),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
            caller_sleeping: AtomicBool::new(false),
            generation: AtomicU64::new(0),
            active: AtomicUsize::new(1),
            next_task: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            parks,
        });
        // Place the caller (worker 0) and helpers on performance cores first,
        // spilling onto efficiency cores only when more threads are requested
        // than there are big cores. The caller's original affinity is restored
        // when the pool is dropped.
        #[allow(unused_mut)]
        let mut worker_cpus: Vec<Option<usize>> = vec![None; threads];
        #[cfg(any(target_os = "linux", target_os = "android"))]
        let mut saved_affinity: Option<[u64; affinity::MASK_WORDS]> = None;
        #[cfg(any(target_os = "linux", target_os = "android"))]
        {
            // Do not wrap worker IDs onto already occupied cores when the
            // process is restricted to a smaller CPU set.
            if let Some((cpus, orig)) = detect_big_little().filter(|(cpus, _)| threads <= cpus.len()) {
                if !cpus.is_empty() && affinity::set_single(cpus[0]) {
                    saved_affinity = Some(orig);
                    for (id, slot) in worker_cpus.iter_mut().enumerate().skip(1) {
                        *slot = Some(cpus[id]);
                    }
                }
            }
        }
        let mut workers = Vec::with_capacity(threads.saturating_sub(1));
        for id in 1..threads {
            let sh = Arc::clone(&shared);
            let cpu = worker_cpus[id];
            let spawned = thread::Builder::new()
                .name(format!("rustllm-w{id}"))
                .spawn(move || {
                    #[cfg(any(target_os = "linux", target_os = "android"))]
                    if let Some(cpu) = cpu {
                        let _ = affinity::set_single(cpu);
                    }
                    #[cfg(not(any(target_os = "linux", target_os = "android")))]
                    let _ = cpu;
                    worker_loop(sh, id)
                });
            match spawned {
                Ok(handle) => workers.push(handle),
                Err(e) => {
                    // Restore the caller affinity before reporting the failure.
                    #[cfg(any(target_os = "linux", target_os = "android"))]
                    if let Some(orig) = saved_affinity {
                        let _ = affinity::set(&orig);
                    }
                    return Err(format!("failed to spawn worker thread {id}: {e}"));
                }
            }
        }
        Ok(Self {
            shared,
            workers,
            threads,
            #[cfg(any(target_os = "linux", target_os = "android"))]
            saved_affinity,
        })
    }

    /// Total threads participating in a job, including the caller.
    #[inline]
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Number of worker threads in addition to the caller.
    #[inline]
    pub fn worker_count(&self) -> usize {
        self.workers.len()
    }

    /// Execute `f(worker_id, task)` for `task in 0..n_tasks` using all threads.
    pub fn parallel_for<F>(&self, n_tasks: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        self.parallel_for_limited(n_tasks, self.threads, f);
    }

    /// Execute `f(worker_id, task)` using at most `max_threads` participants
    /// (including the caller). Does not allocate.
    pub fn parallel_for_limited<F>(&self, n_tasks: usize, max_threads: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if n_tasks == 0 {
            return;
        }
        let active = n_tasks.min(max_threads.clamp(1, self.threads)).max(1);
        if active <= 1 || self.workers.is_empty() {
            for task in 0..n_tasks {
                f(0, task);
            }
            return;
        }

        let data = &f as *const F as *const ();
        let job = Job {
            run: run_job::<F>,
            data,
            n_tasks,
            active,
        };
        // Single caller: all previous active workers finished before we got
        // here, so writing the payload and resetting the counters is safe.
        unsafe {
            *self.shared.job.0.get() = job;
        }
        self.shared.next_task.store(0, Ordering::Relaxed);
        self.shared.finished.store(0, Ordering::Relaxed);
        self.shared.active.store(active, Ordering::Relaxed);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);

        // Wake only parked participating workers. The SeqCst generation store
        // / sleeping load pair (with the worker's SeqCst announce-before-check
        // protocol) prevents lost wakeups without locking in the hot path.
        for id in 1..active {
            let park = &self.shared.parks[id];
            if park.sleeping.load(Ordering::SeqCst) {
                let _guard = park.mutex.lock().unwrap();
                park.cv.notify_one();
            }
        }

        // Caller participates as worker 0.
        loop {
            let task = self.shared.next_task.fetch_add(1, Ordering::Relaxed);
            if task >= n_tasks {
                break;
            }
            f(0, task);
        }

        let need = active - 1;
        if need > 0 {
            let mut spins = 0u32;
            while self.shared.finished.load(Ordering::Acquire) < need {
                if spins < CALLER_SPINS {
                    core::hint::spin_loop();
                    spins += 1;
                } else {
                    let mut guard = self.shared.done_lock.lock().unwrap();
                    self.shared.caller_sleeping.store(true, Ordering::SeqCst);
                    while self.shared.finished.load(Ordering::SeqCst) < need {
                        guard = self.shared.done_cv.wait(guard).unwrap();
                    }
                    self.shared.caller_sleeping.store(false, Ordering::Relaxed);
                    break;
                }
            }
        }
    }
}

fn worker_loop(shared: Arc<Shared>, id: usize) {
    let mut last_generation = 0u64;
    loop {
        // Wait for a job in which this worker participates.
        let mut spins = 0u32;
        loop {
            if shared.stop.load(Ordering::Acquire) {
                return;
            }
            let g = shared.generation.load(Ordering::Acquire);
            if g != last_generation {
                last_generation = g;
                let active = shared.active.load(Ordering::Relaxed);
                if id < active {
                    break;
                }
                // Inactive for this job: keep waiting for a wider job.
            }
            if spins < WORKER_SPINS {
                core::hint::spin_loop();
                spins += 1;
                continue;
            }
            // Park on this worker's own condvar, announcing sleep before
            // re-checking for a concurrent publication.
            let park = &shared.parks[id];
            let mut guard = park.mutex.lock().unwrap();
            park.sleeping.store(true, Ordering::SeqCst);
            let g = shared.generation.load(Ordering::SeqCst);
            let active = shared.active.load(Ordering::SeqCst);
            if !shared.stop.load(Ordering::SeqCst) && !(g != last_generation && id < active) {
                guard = park.cv.wait(guard).unwrap();
            }
            park.sleeping.store(false, Ordering::SeqCst);
            drop(guard);
            spins = 0;
        }

        // Acquire pairs with the caller's SeqCst generation store; the job
        // payload is immutable until every active worker increments finished.
        let job = unsafe { *shared.job.0.get() };
        debug_assert!(id < job.active);
        loop {
            let task = shared.next_task.fetch_add(1, Ordering::Relaxed);
            if task >= job.n_tasks {
                break;
            }
            // SAFETY: `job.data` points to the closure in `parallel_for_limited`,
            // which cannot return until every active worker increments
            // `finished`. `job.run` is monomorphized for the same `F`.
            unsafe {
                (job.run)(job.data, id, task);
            }
        }
        let prev = shared.finished.fetch_add(1, Ordering::SeqCst);
        let need = job.active - 1;
        if prev + 1 == need && shared.caller_sleeping.load(Ordering::SeqCst) {
            let _guard = shared.done_lock.lock().unwrap();
            shared.done_cv.notify_one();
        }
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::SeqCst);
        self.shared.generation.fetch_add(1, Ordering::SeqCst);
        for park in &self.shared.parks {
            if park.sleeping.load(Ordering::SeqCst) {
                let _guard = park.mutex.lock().unwrap();
                park.cv.notify_one();
            }
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
        #[cfg(any(target_os = "linux", target_os = "android"))]
        if let Some(orig) = self.saved_affinity {
            let _ = affinity::set(&orig);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_sum_and_reuse() {
        let pool = ThreadPool::new(4).unwrap();
        assert_eq!(pool.threads(), 4);
        for round in 0..50u64 {
            let n = 1000usize;
            let total = AtomicU64::new(0);
            pool.parallel_for(n, |_wid, task| {
                total.fetch_add(task as u64 + round, Ordering::Relaxed);
            });
            let expected = (0..n as u64).map(|t| t + round).sum::<u64>();
            assert_eq!(total.load(Ordering::Relaxed), expected);
        }
    }

    #[test]
    fn nested_and_single_task() {
        let pool = ThreadPool::new(3).unwrap();
        let hits = AtomicUsize::new(0);
        pool.parallel_for(1, |_, _| {
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 1);
        let hits = AtomicUsize::new(0);
        pool.parallel_for_limited(100, 2, |wid, _| {
            assert!(wid < 2);
            hits.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(hits.load(Ordering::Relaxed), 100);
    }

    #[test]
    fn mixed_width_jobs_are_correct() {
        let pool = ThreadPool::new(6).unwrap();
        let mut order = Vec::new();
        for round in 0..400u64 {
            let width = 1 + (round as usize % 6);
            // Vary task counts, including tiny jobs.
            let n = [1usize, 2, 7, 33, 128][(round as usize / 3) % 5];
            let total = AtomicU64::new(0);
            pool.parallel_for_limited(n, width, |wid, task| {
                assert!(wid < width, "worker {wid} >= width {width}");
                total.fetch_add(task as u64 + round, Ordering::Relaxed);
            });
            let expected: u64 = (0..n as u64).map(|t| t + round).sum();
            assert_eq!(total.load(Ordering::Relaxed), expected, "round {round}");
            order.push(width);
        }
        assert_eq!(order.len(), 400);
    }
}
