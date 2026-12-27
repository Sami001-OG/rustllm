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

struct State {
    stop: bool,
    job: Option<Job>,
}

/// Per-worker parking spot so the caller can wake only participating workers.
struct Park {
    sleeping: Mutex<bool>,
    cv: Condvar,
}

struct Shared {
    state: Mutex<State>,
    /// Separate mutex for completion notifications so workers can acquire
    /// `state` to pick up a job while the caller waits for completion.
    done_lock: Mutex<()>,
    done_cv: Condvar,
    generation: AtomicU64,
    active: AtomicUsize,
    next_task: AtomicUsize,
    finished: AtomicUsize,
    stop: AtomicBool,
    parks: Vec<Park>,
}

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
                sleeping: Mutex::new(false),
                cv: Condvar::new(),
            });
        }
        let shared = Arc::new(Shared {
            state: Mutex::new(State { stop: false, job: None }),
            done_lock: Mutex::new(()),
            done_cv: Condvar::new(),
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
        {
            let mut st = self.shared.state.lock().unwrap();
            self.shared.next_task.store(0, Ordering::Relaxed);
            self.shared.finished.store(0, Ordering::Relaxed);
            st.job = Some(job);
            self.shared.active.store(active, Ordering::SeqCst);
            self.shared.generation.fetch_add(1, Ordering::SeqCst);
        }
        // Wake only the workers that participate in this job and are parked.
        for id in 1..active {
            let park = &self.shared.parks[id];
            let sleeping = park.sleeping.lock().unwrap();
            if *sleeping {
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
                    while self.shared.finished.load(Ordering::Acquire) < need {
                        guard = self.shared.done_cv.wait(guard).unwrap();
                    }
                    break;
                }
            }
        }
        // Invalidate the job payload before the closure goes out of scope.
        let mut st = self.shared.state.lock().unwrap();
        st.job = None;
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
                let active = shared.active.load(Ordering::Acquire);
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
            // Park on this worker's own condvar, re-checking after announcing
            // sleep so a concurrent publish cannot be missed.
            let park = &shared.parks[id];
            let mut sleeping = park.sleeping.lock().unwrap();
            *sleeping = true;
            let g = shared.generation.load(Ordering::SeqCst);
            let active = shared.active.load(Ordering::SeqCst);
            if !shared.stop.load(Ordering::SeqCst) && !(g != last_generation && id < active) {
                sleeping = park.cv.wait(sleeping).unwrap();
            }
            *sleeping = false;
            spins = 0;
        }

        let job = {
            let st = shared.state.lock().unwrap();
            // A previously inactive worker can observe the old generation
            // followed by the next job's wider active count. Bind its cursor
            // to the payload under the publication lock, or it could count
            // itself twice and release the caller before other workers finish.
            last_generation = shared.generation.load(Ordering::Relaxed);
            match st.job {
                Some(j) if id < j.active => j,
                _ => continue,
            }
        };
        // All workers that reach this point satisfy id < job.active.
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
        // Increment and notify while holding the completion mutex to avoid a
        // lost wakeup when the caller transitions from spinning to waiting.
        let _done = shared.done_lock.lock().unwrap();
        shared.finished.fetch_add(1, Ordering::Release);
        shared.done_cv.notify_one();
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap();
            st.stop = true;
            self.shared.stop.store(true, Ordering::SeqCst);
            self.shared.generation.fetch_add(1, Ordering::SeqCst);
        }
        for park in &self.shared.parks {
            let _sleeping = park.sleeping.lock().unwrap();
            park.cv.notify_one();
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
