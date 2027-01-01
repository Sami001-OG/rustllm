# I02: Qwen4 hosted feasibility

Status: **BLOCKED: infrastructure** — preflight tooling and a runnable free-runner workflow are saved and locally tested, but no authorized free hosted execution was available in this session. No paid fallback is used and no model weights were downloaded, uploaded, or stored locally.

## Preflight result on the local Termux lab

`python3 scripts/qwen4_hosted_preflight.py --check-remote --out docs/qwen4/hosted_preflight_local.json`:

| Check | Measured |
|---|---:|
| Artifact (pinned 3-shard Q4_K_M) | 32,897,838,496 B = 30.638 GiB |
| Required free space (artifact + ~9.36 GiB workspace headroom) | 42,949,672,960 B = 40 GiB |
| Local disk free (`/data/user/0`) | 925,986,816 B = 0.862 GiB → **insufficient** |
| Local MemTotal / MemAvailable | 5.461 GiB / 1.522 GiB (minimum preflight 8 GiB available) → **insufficient** |
| Remote HEAD shard 00001 | HTTP 200, Content-Length 10,948,032 |
| Remote HEAD shard 00002 | HTTP 200, Content-Length 27,989,660,224 |
| Remote HEAD shard 00003 | HTTP 200, Content-Length 4,897,230,240 |
| Status | **blocked** (disk + RAM blockers) |

The remote URLs are reachable and advertise exact shard byte sizes; no tensor payload was requested. Local storage remains below the 400 MB GGUF policy.

## Free-hosted internet feasibility assessment

These are documented/observed public limits, not an executed benchmark:

- **GitHub Actions public standard `ubuntu-latest`**: documented 4 vCPU / 16 GB RAM / 14 GB SSD guaranteed; job limit 6 hours. A 2026 runner-images issue reports public 4-core VMs currently have ~150 GB disk (~87–90 GB free), but explicitly says only 14 GB is guaranteed. The 30.64 GiB artifact (40 GiB recommended free with workspace) does **not** fit the documented guarantee and may fit actual 4-core public VMs, subject to `df`/`free` preflight on the runner. RAM 16 GB could suffice for streaming rustllm, but the pinned full BF16 Transformers reference (113,646,722,552 B ≈ 105.85 GiB of safetensors) does not fit this runner's RAM/disk, so I03's reference-first requirement is not satisfied on standard free GitHub runners.
- **Google Colab free**: dynamic/unpublished limits; observed standard CPU/T4 runtimes around 12.7 GiB RAM, roughly 60–226 GiB disk depending on instance, free T4 16 GB VRAM, maximum free run up to 12 hours and no persistence guarantee. The GGUF artifact may fit disk on some instances, but not guaranteed; the full BF16 reference cannot fit host RAM/disk there either. No free account/runtime was connected in this session.
- **Local Termux**: far below both disk and RAM requirements (table above). Do not download the artifact on the phone.

**Conclusion:** the artifact itself is reachable and may fit the actual disk of some free runners, but a free host capable of running the independent pinned full-model reference **and** rustllm on the same artifact is not verified. I02 remains `BLOCKED: infrastructure` until the saved workflow is run on an authorized free runner/lab with sufficient disk, RAM and time, or a tractable memory-efficient reference plan is defined (without silently changing the reference contract). No paid service or credentials are requested or used.

## Saved runnable job/script

- `.github/workflows/qwen4-hosted.yml` (`workflow_dispatch`, free `ubuntu-latest`):
  - default `mode=preflight`: checks disk/RAM, probes remote shard HEADs, verifies manifest/artifact sizes, writes `reports/qwen4-hosted/preflight.json`; no weights fetch.
  - `mode=fetch-verify`: refuses unless preflight status is `feasible`; downloads shards directly to final paths (no second full copy), verifies each exact byte size + SHA-256 from `manifest.json`, writes checksums/reports, uploads **reports only** (never weights or credentials). Job runner is ephemeral; no weights uploaded anywhere.
- `scripts/qwen4_hosted_preflight.py`: pure standard-library preflight/fetch verifier with explicit exit codes (0 preflight report, 2 bad args, 3 fetch blocked/failed); `--fetch` requires `--allow-fetch`, refuses when blocked, removes invalid/partial files, reuses verified shards without re-downloading.
- Local report: `docs/qwen4/hosted_preflight_local.json` (contains no weights/credentials).

## Verification

```sh
PYTHONPATH=scripts python3 -m unittest test_qwen4_hosted_preflight -q   # 5 tests OK
python3 scripts/qwen4_hosted_preflight.py --check-remote --out docs/qwen4/hosted_preflight_local.json
```

The script tests cover manifest validation, disk/RAM blockers, mocked feasibility, remote HEAD success/failure, direct-to-final-path fetch with size+SHA-256 verification, invalid file cleanup, reuse of valid shards, and refusal of `--fetch` without `--allow-fetch` or when blocked. Workflow YAML was parsed locally; the workflow itself has **not** been executed on GitHub Actions (branch is local/unpushed and no hosted authorization was used).

## Remaining work / blockers

- I02 hosted execution: **BLOCKED: infrastructure** (free host with sufficient disk/RAM/time for artifact + pinned reference not verified; local disk/RAM insufficient).
- I03 first real generation remains blocked on I02 (no verified authorized free host with enough disk/RAM/time). The local Q4_K_M mixed-quant tensor-binding prerequisite ([`QUANT_BINDING.md`](QUANT_BINDING.md)) and opt-in CLI `run`/`logits` split path ([`CLI_WIRING.md`](CLI_WIRING.md)) are implemented and synthetically tested; real-checkpoint loading/tokenizer/hosted verification remain unexecuted. I04/I05 follow I03.
- M04/M05 hosted fixed-cap/512 MiB measurements remain blocked by authorized hosted cgroup access; R01–R03 and D01+ remain queued.
