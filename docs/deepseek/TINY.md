# DeepSeek tiny-random stage (D02-local)

Status: **tiny loader/kernels/forward implemented and verified against an independent pure-Python reference; real checkpoint support BLOCKED: storage/infrastructure (475.251 GiB artifact vs ~10 GiB free disk / 5.5 GiB RAM locally, measured 2027-01-02).**

- Kernels: `crates/kernels/src/deepseek.rs` (feature `deepseek`) — see `docs/deepseek/FEASIBILITY.md` for the pinned format and `GAPS.md` (2027-01-02 section) for the full remaining-gap list.
- Loader/model: `crates/core/src/deepseek.rs` (feature `deepseek`) — mmap safetensors views, index support, config parser, per-token forward with split-chunk state.
- Fixture: `scripts/deepseek_tiny_fixture.py` generates `docs/deepseek/fixtures/tiny/` (3 layers, ratios [0,2,2], kv/index source layer 1, Engram layer 1, 4 experts top-2, hc_mult 2). Regenerate with `python3 scripts/deepseek_tiny_fixture.py`.
- Test: `cargo test --locked -p rustllm-core --release --features deepseek --test deepseek_tiny` (logits vs Python reference, Engram hash IDs exact, split run bit-identical, loader negative tests).
- Known non-goals at this stage: Engram token-map/multiplier derivation (fixture-provided tensors), fused quantized GEMM kernels, batched prefill, zero-allocation forward, vision, MTP/DSpark, tensor-parallel shards.
