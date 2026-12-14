#!/usr/bin/env python3
"""Run/re-analyze the TP1 gate/up split-K screen. Standard library only."""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def command_output(argv):
    try:
        p = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=30)
        return {"argv": argv, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"argv": argv, "error": str(e)}


def phase_commands(args, out):
    common = [str(Path(args.probe).resolve()), "tp1-gu", "--model", str(Path(args.model).resolve()),
              "--prompt", str(Path(args.prompt).resolve()), "--contexts", args.contexts,
              "--shapes", args.shapes, "--splits", args.splits, "--warmup", str(args.warmup),
              "--device", str(args.device), "--kv", args.kv, "--head-w4", str(args.head_w4),
              "--drafter-bytes", str(args.drafter_bytes)]
    if args.drafter:
        common += ["--drafter", str(Path(args.drafter).resolve())]
    phases = [("profile", 0, 1, 2, min(args.steps, 8)),
              ("eager", 0, 0, args.rounds, args.steps), ("graphs", 1, 0, args.rounds, args.steps)]
    return [(name, common + ["--graphs", str(graphs), "--profile", str(profile), "--rounds", str(rounds),
                            "--steps", str(steps), "--output", str(out / (name + ".jsonl"))])
            for name, graphs, profile, rounds, steps in phases]


def read_phase(path):
    rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
    if not rows or rows[0].get("type") != "meta" or rows[0].get("schema") != 1:
        raise ValueError(f"{path.name}: missing/unsupported metadata")
    meta = rows[0]
    if meta["profile"] and meta["graphs"]:
        raise ValueError(f"{path.name}: profile timings must be eager")
    if rows[-1].get("type") != "complete":
        raise ValueError(f"{path.name}: incomplete run; inspect its log")
    trials = [r for r in rows if r.get("type") == "trial"]
    if not trials:
        raise ValueError(f"{path.name}: no trials")
    for r in trials:
        times = r.get("samples_ms", [])
        if len(times) != meta["steps"] or any(not isinstance(x, (float, int)) or not math.isfinite(x) or x <= 0 for x in times):
            raise ValueError(f"{path.name}: invalid step samples")
        if not math.isfinite(r["median_ms"]) or r["median_ms"] <= 0:
            raise ValueError(f"{path.name}: invalid median")
        if not math.isclose(r["median_ms"], sorted(times)[len(times) // 2], rel_tol=1e-8):
            raise ValueError(f"{path.name}: median does not match samples")
        if meta["graphs"] and not r["graph_count"]:
            raise ValueError(f"{path.name}: graph mode did not record graphs")
        if r["split"] == meta["baseline_split"] and r["audit_unequal"]:
            raise ValueError(f"{path.name}: baseline output is not repeatable")
        if any(not math.isfinite(r[k]) or r[k] < 0 for k in ("audit_max_abs", "audit_relative_rms")):
            raise ValueError(f"{path.name}: invalid audit values")
        if not 0 <= r["audit_picks_equal"] <= r["audit_rows"] or r["audit_rows"] != r["seqs"] * r["rows"]:
            raise ValueError(f"{path.name}: invalid audit row count")
        if meta["profile"] and (not r["gpu_ms"] or any(not math.isfinite(v) or v < 0 for v in r["gpu_ms"].values())):
            raise ValueError(f"{path.name}: missing/invalid GPU stage times")
    return meta, trials


def paired_results(meta, trials):
    groups = {}
    for row in trials:
        key = (row["context"], row["seqs"], row["rows"], row["round"])
        groups.setdefault(key, []).append(row)
    expected = {(c, s["seqs"], s["rows"], rep) for c in meta["contexts"] for s in meta["shapes"] for rep in range(meta["rounds"])}
    if set(groups) != expected:
        raise ValueError("missing or unexpected context/shape/round groups")
    paired = []
    for key, group in groups.items():
        before = [r for r in group if r["role"] == "before"]
        after = [r for r in group if r["role"] == "after"]
        if len(before) != 1 or len(after) != 1:
            raise ValueError(f"{key}: need one baseline anchor on each side")
        a, b = before[0], after[0]
        if a["split"] != meta["baseline_split"] or b["split"] != meta["baseline_split"] or b["order"] <= a["order"]:
            raise ValueError(f"{key}: invalid anchor order/split")
        if len({r["timed_position"] for r in group}) != 1:
            raise ValueError(f"{key}: trials began timing at different context positions")
        if len({r["order"] for r in group}) != len(group):
            raise ValueError(f"{key}: duplicate trial order")
        expected_splits = set(meta["splits"]) - {meta["baseline_split"]}
        actual_splits = [r["split"] for r in group if r["role"] == "candidate"]
        if set(actual_splits) != expected_splits or len(actual_splits) != len(expected_splits) or len(group) != len(expected_splits) + 2:
            raise ValueError(f"{key}: missing/duplicate/unexpected split candidates")
        for r in group:
            if r["role"] != "candidate":
                continue
            fraction = (r["order"] - a["order"]) / (b["order"] - a["order"])
            if not 0 < fraction < 1:
                raise ValueError(f"{key}: candidate not bracketed by anchors")
            # Approximate gradual drift using the two neighboring baseline runs. Raw values remain saved.
            baseline_ms = a["median_ms"] + fraction * (b["median_ms"] - a["median_ms"])
            paired.append({**r, "graphs": meta["graphs"], "baseline_split": meta["baseline_split"],
                           "baseline_ms": baseline_ms, "delta_pct": 100 * (r["median_ms"] / baseline_ms - 1),
                           "anchor_drift_pct": 100 * (b["median_ms"] / a["median_ms"] - 1)})
    return paired


def write_csv(path, rows):
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0])
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def analyze(out):
    errors, timing, profiles, raw = [], [], [], []
    for phase in ("profile", "eager", "graphs"):
        if not (out / (phase + ".jsonl")).is_file():
            errors.append(f"Missing {phase}.jsonl")
    for path in sorted(out.glob("*.jsonl")):
        try:
            meta, trials = read_phase(path)
            paired = paired_results(meta, trials)  # validates anchors for profiled runs too
            if meta["profile"]:
                for r in trials:
                    profiles.append({"phase": path.stem, "context": r["context"], "seqs": r["seqs"], "rows": r["rows"],
                                     "round": r["round"], "split": r["split"], "role": r["role"], **r["gpu_ms"]})
            else:
                raw.extend(paired)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            errors.append(str(e))
    if not list(out.glob("*.jsonl")):
        errors.append("No phase result files found")
    grouped = {}
    for r in raw:
        key = (r["context"], r["seqs"], r["rows"], r["graphs"], r["split"])
        grouped.setdefault(key, []).append(r)
    for (ctx, seqs, rows, graphs, split), group in sorted(grouped.items()):
        deltas = [r["delta_pct"] for r in group]
        timing.append({"context": ctx, "seqs": seqs, "rows": rows, "graphs": graphs, "split": split,
                       "baseline_split": group[0]["baseline_split"], "rounds": len(group),
                       "median_step_ms": statistics.median(r["median_ms"] for r in group),
                       "median_delta_pct": statistics.median(deltas), "min_delta_pct": min(deltas), "max_delta_pct": max(deltas),
                       "faster_rounds": sum(d < 0 for d in deltas),
                       "max_abs_anchor_drift_pct": max(abs(r["anchor_drift_pct"]) for r in group),
                       "max_logit_abs_delta": max(r["audit_max_abs"] for r in group),
                       "max_logit_relative_rms": max(r["audit_relative_rms"] for r in group),
                       "max_pick_mismatches": max(r["audit_rows"] - r["audit_picks_equal"] for r in group)})
    write_csv(out / "summary.csv", timing)
    write_csv(out / "profiles.csv", profiles)
    with (out / "analysis.json").open("w") as f:
        json.dump({"schema": 1, "errors": errors, "summary": timing, "paired_trials": raw, "profiles": profiles}, f, indent=2, allow_nan=False)
    lines = ["# TP1 gate/up split-K screen", "", "Negative delta means a faster forced verification step. Profile-mode wall times are excluded.",
             "Each candidate is compared with baseline anchors on both sides; interpolation approximates gradual drift.",
             "These are target-model kernel experiments, not served decode rates or a model-quality gate.", "",
             "| Context | Shape | Graphs | Split | Step ms | Delta % | Range % | Faster rounds | Max anchor drift % | Pick mismatches |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in timing:
        lines.append(f"| {r['context']} | {r['seqs']}x{r['rows']} | {int(r['graphs'])} | {r['split']} | {r['median_step_ms']:.3f} | "
                     f"{r['median_delta_pct']:+.2f} | {r['min_delta_pct']:+.2f}..{r['max_delta_pct']:+.2f} | "
                     f"{r['faster_rounds']}/{r['rounds']} | {r['max_abs_anchor_drift_pct']:.2f} | {r['max_pick_mismatches']} |")
    lines += ["", "Inspect profiles.csv for baseline stage costs and candidate gate_up GPU times. Keep all raw JSONL/logs.",
              "Split-K changes summation order. Audit differences are reported, not silently treated as bit-exact.",
              "A timing winner still needs served A/B, draft acceptance, logprob/perplexity and quality checks before any default change."]
    if errors:
        lines += ["", "## Invalid or incomplete phases", ""] + ["- " + e for e in errors]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n")
    return not errors


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--analyze-only", type=Path, help="rebuild CSV/JSON/Markdown from an existing result directory; no GPU needed")
    p.add_argument("--model")
    p.add_argument("--prompt", help="UTF-8 source/code text; repeated to each context length if needed")
    p.add_argument("--drafter", help="DSpine b16 checkpoint required for 1x16")
    p.add_argument("--out", type=Path)
    p.add_argument("--probe", default=str(ROOT / "build/xenithium-probe"))
    p.add_argument("--contexts", default="8192")
    p.add_argument("--shapes", default="1x1,1x4,1x8,4x4")
    p.add_argument("--splits", default="1,2,4,8,16")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--steps", type=int, default=32)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--head-w4", type=int, choices=[0, 1], default=0)
    p.add_argument("--drafter-bytes", type=int, choices=[1, 2, 4], default=2)
    p.add_argument("--kv", choices=["bf16", "int8", "int8-v4"], default="int8-v4")
    p.add_argument("--build", action="store_true", help="build xenithium-probe first")
    p.add_argument("--dry-run", action="store_true", help="save commands and provenance only; no compiler or GPU calls")
    a = p.parse_args(argv)
    if a.analyze_only:
        return 0 if analyze(a.analyze_only.resolve()) else 1
    if not a.model or not a.prompt:
        p.error("--model and --prompt are required")
    if a.rounds < 2 or a.rounds > 100 or not 4 <= a.steps <= 1024 or not 4 <= a.warmup <= 128:
        p.error("rounds 2..100, steps 4..1024, warmup 4..128")
    model, prompt = Path(a.model).resolve(), Path(a.prompt).resolve()
    if not (model / "config.json").is_file() or not prompt.is_file():
        p.error("model/config.json and prompt file must exist")
    try:
        contexts = [int(x) for x in a.contexts.split(",")]
        splits = [int(x) for x in a.splits.split(",")]
        shapes = [tuple(map(int, x.split("x"))) for x in a.shapes.split(",")]
        if not contexts or any(x < 64 or x > 131072 or x % 64 for x in contexts):
            raise ValueError("contexts must be page aligned, 64..131072")
        if not splits or any(x not in (1, 2, 4, 8, 16) for x in splits):
            raise ValueError("splits must be 1,2,4,8,16")
        if not shapes or any(len(x) != 2 or not 1 <= x[0] <= 4 or not 1 <= x[1] <= 16 or x[0] * x[1] > 32 for x in shapes):
            raise ValueError("shapes need 1..4 sequences, 1..16 rows and at most 32 total rows")
        if any(x[1] > 8 for x in shapes) and not a.drafter:
            raise ValueError("16-row shapes need --drafter pointing at DSpine b16")
    except ValueError as e:
        p.error(str(e))
    if a.drafter and not (Path(a.drafter) / "config.json").is_file():
        p.error("drafter/config.json must exist")
    out = (a.out or ROOT / "profiles" / ("tp1-gu-" + datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))).resolve()
    out.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    excluded = [key for key in env if key.startswith(("XEN_TRAINED_QSA_", "XEN_QSA_"))]
    for key in excluded:
        env.pop(key)
    env["XEN_TP1_MIX_NORM"] = "0"
    commands = phase_commands(a, out)
    manifest = {"schema": 1, "commands": commands, "excluded_env_keys": excluded,
                "model_config_sha256": hashlib.sha256((model / "config.json").read_bytes()).hexdigest(),
                "prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest(),
                "selected_env": {k: env[k] for k in ("ZE_AFFINITY_MASK", "XEN_EMU_CARD", "XEN_LAUNCH_PROFILE", "XEN_TP1_MIX_NORM") if k in env},
                "git": command_output(["git", "rev-parse", "HEAD"]), "worktree": command_output(["git", "status", "--short"])}
    if not a.dry_run:
        manifest["machine"] = [command_output(c) for c in (["uname", "-a"], ["icpx", "--version"], ["xpu-smi", "discovery"],
                                ["dpkg-query", "-W", "libze-intel-gpu1", "intel-opencl-icd", "libigc2", "libze1"])]
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("Results:", out, flush=True)
    if a.dry_run:
        print(json.dumps(commands, indent=2))
        return 0
    status = {"complete": False, "phases": {}}
    try:
        if a.build:
            with (out / "build.log").open("w") as log:
                subprocess.run(["bash", "scripts/build-host.sh", "xenithium-probe"], cwd=ROOT, env=env,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
        for name, command in commands:
            print("Running", name, "(progress in", out / (name + ".log"), ")", flush=True)
            with (out / (name + ".log")).open("w") as log:
                run = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            status["phases"][name] = run.returncode
            if run.returncode:
                raise RuntimeError(f"{name} failed ({run.returncode}); see {name}.log")
        status["complete"] = analyze(out)
        if not status["complete"]:
            raise RuntimeError("result validation failed; see RESULTS.md")
    except (OSError, RuntimeError, subprocess.CalledProcessError, KeyboardInterrupt) as e:
        status["error"] = str(e)
        analyze(out)  # preserve any usable completed phase, explicitly mark incomplete phases
        print(str(e), file=sys.stderr)
    finally:
        (out / "status.json").write_text(json.dumps(status, indent=2))
    print("Send back the entire directory, especially RESULTS.md, summary.csv, profiles.csv and the raw JSONL/logs.")
    return 0 if status["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
