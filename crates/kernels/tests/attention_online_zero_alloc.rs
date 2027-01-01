//! Verifies the Flash-style online-softmax attention kernel is allocation-free
//! after setup across decode (len small) and long-context prefills.
use rustllm_kernels::{attention_head_online, ComputeContext, KernelBackend};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

struct CountingAlloc;
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc(layout)
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.alloc_zeroed(layout)
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        System.realloc(ptr, layout, new_size)
    }
}
#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn online_attention_does_not_allocate_after_warmup() {
    let ctx = ComputeContext::new(KernelBackend::Auto, 1).unwrap();
    let hd = 256usize;
    let max_len = 1025usize;
    let q = vec![0.03125f32; hd];
    let k = vec![0.015625f32; max_len * hd];
    let v = vec![0.046875f32; max_len * hd];
    let mut out = vec![0.0f32; hd];
    for len in [1usize, 32, 33, 257, 1025] {
        attention_head_online(&ctx, &q, &k[..len * hd], &v[..len * hd], len, 0.0625, &mut out);
    }
    let start = ALLOCS.load(Ordering::Relaxed);
    for len in [1usize, 32, 33, 257, 1025] {
        attention_head_online(&ctx, &q, &k[..len * hd], &v[..len * hd], len, 0.0625, &mut out);
    }
    let used = ALLOCS.load(Ordering::Relaxed) - start;
    assert_eq!(used, 0, "online attention allocated {used} times after warmup");
    assert!(out.iter().all(|v| v.is_finite()));
}
