# TP1 gate/up split-K screen

This experiment measures the dense qwen35 target's full verification steps while varying only the fused
MLP gate/up split-K. It does not change the shipped split or start/stop a server. A single idle Intel Arc
Linux GPU, the normal Xenithium toolchain, and a compatible dense int4 group-128 checkpoint are required.
This revision is rebased onto upstream `58d83c2` and awaits oneAPI compilation and GPU validation;
host-side runner/analyzer tests are included. Earlier tester summaries on `ab8e45b` showed a promising
KS4 versus KS8 result for 16 total verification rows, but those timings do not validate this revision.
No served-throughput or model-quality improvement is established.

## Run

From a checkout with the patch applied:

```bash
python3 tests/test_tp1_gu_sweep.py
bash scripts/tp1-gu-sweep.sh --build \
  --model /path/to/27b-checkpoint \
  --prompt tools/bench/corpus/engine/code/01-batch_engine.cpp \
  --out /path/to/fresh-results-directory
```

The output directory must not already exist. The default screen uses contexts of 8192 tokens, shapes
`1x1,1x4,1x8,4x4` (sequences x verification rows), splits `1,2,4,8,16`, six rounds, 32 timed steps per trial,
and eight warm-up steps on each side of an untimed output audit. The prompt is raw text, not chat-templated;
its tokens repeat if the context is longer than the file. The report records the prompt hash and token count.

To include the important 16-row shape, supply a drafter trained on blocks of at least 16 (DSpine b16):

```bash
bash scripts/tp1-gu-sweep.sh --build \
  --model /path/to/27b-checkpoint --drafter /path/to/dspine-b16 \
  --shapes 1x1,1x4,1x8,1x16,4x4 --contexts 8192,32768 --splits 4,8 \
  --prompt /path/to/real-code-or-agent-text.txt \
  --out /path/to/another-fresh-directory
```

The drafter enables the target's 16-row verify path and feature capture; this screen does not generate
drafts or measure acceptance. Use `--drafter-bytes 1|2|4` for its matrix format (default 2; 4 is runtime RTN
int4, not a claim that every published int4 drafter is compatible). Match your checkpoint's head with
`--head-w4 1` for an int4-only target head; the default is 0. `--kv` accepts `int8-v4` (default),
`int8` or `bf16`. The retired `int8-v4h` option is not supported on current upstream. More contexts/slots and a drafter require more VRAM. A fixed per-slot KV
layout and a 2 GiB host snapshot budget are used; a refusal or out-of-memory error is a failed run, not a result.

`--device N` selects a visible device; `ZE_AFFINITY_MASK` may restrict visibility before launch. The runner
records these settings and driver/compiler information. It disables the failed RMSNorm experiment and
removes inherited trained-QSA/selector switches, listing the removed names in the manifest. This initial
screen has no trained selector or sparse walk; re-test any winner with production settings afterward.

Use `--dry-run` to save the commands without compiling or touching a GPU. It still needs a checkpoint
config and prompt file. To regenerate reports on another machine, Python's standard library is enough:

```bash
python3 scripts/tp1-gu-sweep.py --analyze-only /path/to/results-directory
```

## Measurement

The probe loads the target once per phase, prefills each slot at the shipped split, and snapshots the
committed state. Every trial restores the same prefix and forces exactly the same token IDs. It accepts
one row per sequence per step; this is a target-step experiment, not speculative decoding throughput.

Within each round, the shipped split brackets a deterministically shuffled list of candidates. Timing
starts at the same context position after warm-up, an untimed logits audit, and a second warm-up. Graph
recording is outside the timing window; the graph cache key now includes the gate/up target so another
candidate's graph cannot be silently reused. The probe verifies that graph mode actually records graphs.

Three phases run in separate processes:

1. **profile:** eager kernels on profiling queues; reports GPU span and summed stage times, including
   gate/up, down, GDN core/projections, attention, norms and head. These wall times never enter rankings.
2. **eager:** step wall times without event profiling or graphs.
3. **graphs:** step wall times without event profiling, with step graph replay.

Snapshots include GDN/drafter state; prefix KV below the saved page-aligned position is not overwritten.
Baseline audit logits must remain bit-identical across restores, otherwise the probe fails. Each candidate's
audit reports changed BF16-rounded logits, maximum absolute and relative RMS difference, and top-1 agreement.
Split-K changes summation order, so candidate differences are diagnostics, not automatically a failure or
a successful model-quality validation. Nonfinite logits fail the run.

## Results to send back

Send the entire result directory. It contains:

- `RESULTS.md`, `summary.csv`, `analysis.json`: paired step-time deltas, per-round range, consistency,
  baseline-anchor drift and output differences. Negative delta means a faster step.
- `profiles.csv`: GPU stage times from the separate eager profiling phase. Inspect baseline gate/up share
  before deciding that a split-K change is worth further work.
- `profile.jsonl`, `eager.jsonl`, `graphs.jsonl`: metadata and every raw trial/sample, flushed as they run.
- Logs, `manifest.json` (exact commands, checkpoint-config/prompt hashes, versions and worktree status),
  `status.json`, and optional `build.log`.

The analyzer interpolates between the surrounding baseline runs to approximate gradual drift. The raw
anchors remain available; large drift, noisy or inconsistent deltas need investigation rather than a
speedup claim. Missing phases/rounds/candidates, invalid numbers, missing graphs and changed baseline
outputs are reported as invalid/incomplete. Partial logs are preserved on failure.

There is no automatic winner or default change. A promising split still needs served A/B, draft acceptance,
logprob/perplexity and quality checks. Measurements on one card model do not establish another card's best split.
