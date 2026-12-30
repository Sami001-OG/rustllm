# rustllm: instructions for the next coding session

Goal: generate correct text with **Qwen4-35B-A3B on a CPU using 8 GiB or less**, then try 6 GiB. Keep the fast small-model path. DeepSeek-V4.1-Flash-1214 is a later milestone. Neither target runs yet.

**Start with the first `NEXT:` line in [the handoff](docs/PROGRESS.md).** Find that ID in [the task queue](docs/DELIVERY.md). No previous chat or supervisor is required.

## Copy this prompt into a fresh coding session

```text
Work in the rustllm repository. Read START_HERE.md, docs/PROGRESS.md and
the relevant sections of docs/DELIVERY.md. Execute the NEXT task from
PROGRESS, not the whole roadmap. Do not just describe how to do it.
Inspect the actual source and the task's prerequisites first. Implement
the smallest correct change, test it, review git diff, then update PROGRESS
with evidence, blockers, and the next exact task. Preserve user changes.
Do not invent tensor names, model support, measurements, or passing tests.
If blocked, record the exact reason and move to an independent ready task.
Use only the current model. No paid services, extra agents or large local
weights. Do not merge, tag or publish a release. End with changed files,
checks run, measured results and the next task ID.
```

## Operating rules

1. Run `git status -sb`, `git log -1 --oneline`, `df -h .`. Read project instructions if present. Never reset, clean, overwrite unrelated edits or commit model files. Use a topic branch for implementation. Continue an existing task branch if appropriate.
2. Read only the task, its callers, tests and relevant evidence. Do not load megabytes of archived JSON into the conversation. Use small summaries. One task per commit; if committing is not authorized, leave a reviewable diff.
3. State the expected result before coding. For numerical work create a small independent reference or golden fixture first. A test comparing two wrappers around the same implementation is insufficient.
4. Run the task checks. Mark `DONE` only with the named evidence. `COMPILES`, `SYNTHETIC`, `REAL MODEL`, and `BENCHMARKED` are different levels. A skipped test is not a pass for the skipped behavior.
5. If two attempts fail for the same reason, keep the failure reproducer, record the first divergent value or actual error, and split the work. Do not weaken thresholds or quietly skip a case. If the blocker is access, use the independent queue.
6. Update `docs/PROGRESS.md` **before ending the session**. The next worker should be able to resume from that file alone plus the repository.

For a long unattended coding session, repeat the prompt one ready task at a time, running tests and saving a checkpoint between tasks. Stop when no task is ready, a resource limit is reached, or a user decision is necessary.
