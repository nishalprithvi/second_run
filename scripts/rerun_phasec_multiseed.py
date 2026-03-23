#!/usr/bin/env python3
import argparse
import csv
import json
import math
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def now():
    return datetime.now(timezone.utc).isoformat()


def run(cmd):
    return subprocess.check_output(cmd, text=True).strip()


def append_log(path: Path, message: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def wait_for_job(job_id: str):
    while True:
        state = run(["bash", "-lc", f"squeue -j {job_id} -h -o '%T'"])
        if not state:
            break
        time.sleep(20)
    out = run(["bash", "-lc", f"sacct -j {job_id} --format=State,ExitCode -n -P | head -n 1"])
    return out.split("|")


def summarize_metrics(csv_path: Path):
    rows = list(csv.DictReader(open(csv_path, "r", encoding="utf-8")))
    if not rows:
        raise RuntimeError(f"No metric rows in {csv_path}")
    val_acc = [float(r["val_acc"]) for r in rows]
    best = max(range(len(val_acc)), key=lambda i: val_acc[i])
    return {
        "epochs": len(rows),
        "best_epoch": best,
        "best_val_acc": val_acc[best],
        "final_val_acc": float(rows[-1]["val_acc"]),
        "runtime_seconds": sum(float(r["epoch_seconds"]) for r in rows),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-dir", default="/home/msai/prithvi005/deepLearning/assignment")
    p.add_argument("--seeds", default="6103,6104,6105")
    p.add_argument("--lr", type=float, default=0.025)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--rerun-downstream-if-changed", action="store_true")
    args = p.parse_args()

    base = Path(args.base_dir)
    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    out_dir = base / "summaries" / "repro_check"
    out_dir.mkdir(parents=True, exist_ok=True)
    progress_log = base / "logs" / "phasec_multiseed_progress.log"

    experiments = [
        {"name": "wd_5e4", "wd": 5e-4},
        {"name": "wd_1e4", "wd": 1e-4},
    ]

    rows = []
    for exp in experiments:
        for seed in seeds:
            exp_name = f"{exp['name']}_repro_s{seed}"
            submit_cmd = (
                f"cd {base} && sbatch --job-name={exp_name} "
                f"--export=ALL,BASE_DIR={base},EXP_NAME={exp_name},LR={args.lr},EPOCHS_TOTAL={args.epochs},"
                f"SCHEDULER=cosine,WEIGHT_DECAY={exp['wd']},MIXUP_ALPHA=0.0,NUM_WORKERS=8,SEED={seed} "
                f"slurm/train.slurm"
            )
            out = run(["bash", "-lc", submit_cmd])
            job_id = out.split()[-1]
            append_log(progress_log, f"Submitted {exp_name} as job {job_id}")

            state, exit_code = wait_for_job(job_id)
            append_log(progress_log, f"Job {job_id} done: state={state} exit={exit_code}")
            if state != "COMPLETED":
                raise RuntimeError(f"Run failed for {exp_name}, job={job_id}, state={state}, exit={exit_code}")

            metrics_csv = base / "logs" / f"{exp_name}_metrics.csv"
            m = summarize_metrics(metrics_csv)
            row = {
                "experiment_group": exp["name"],
                "seed": seed,
                "exp_name": exp_name,
                "job_id": job_id,
                "weight_decay": exp["wd"],
                "lr": args.lr,
                "scheduler": "cosine",
                **m,
                "metrics_csv": str(metrics_csv),
                "best_checkpoint": str(base / "checkpoints" / exp_name / "best.pt"),
            }
            rows.append(row)
            append_log(
                progress_log,
                f"RESULT {exp_name} best_val={m['best_val_acc']:.6f} final_val={m['final_val_acc']:.6f}",
            )

    csv_path = out_dir / "phasec_multiseed_runs.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    agg = {}
    for exp_name in ["wd_5e4", "wd_1e4"]:
        vals = [r["best_val_acc"] for r in rows if r["experiment_group"] == exp_name]
        agg[exp_name] = {
            "n": len(vals),
            "mean_best_val_acc": statistics.mean(vals),
            "std_best_val_acc": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
            "all_best_val_acc": vals,
        }

    winner = max(agg.items(), key=lambda kv: kv[1]["mean_best_val_acc"])[0]
    best_cfg = json.loads((base / "summaries" / "best_config.json").read_text(encoding="utf-8"))
    old_wd = float(best_cfg["weight_decay"])
    wd_map = {"wd_5e4": 5e-4, "wd_1e4": 1e-4}
    new_wd = wd_map[winner]
    changed = not math.isclose(old_wd, new_wd, rel_tol=0.0, abs_tol=1e-12)

    decision = {
        "timestamp": now(),
        "seeds": seeds,
        "lr": args.lr,
        "epochs": args.epochs,
        "aggregate": agg,
        "winner_group": winner,
        "old_weight_decay": old_wd,
        "new_weight_decay": new_wd,
        "weight_decay_changed": changed,
        "recommended_next": "rerun_phase_d_and_final_eval" if changed else "keep_existing_downstream_results",
    }
    (out_dir / "phasec_multiseed_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    if changed and args.rerun_downstream_if_changed:
        exp_name = f"mixup_repro_wd_{str(new_wd).replace('.', 'p')}_s{seeds[0]}"
        submit_cmd = (
            f"cd {base} && sbatch --job-name={exp_name} "
            f"--export=ALL,BASE_DIR={base},EXP_NAME={exp_name},LR={args.lr},EPOCHS_TOTAL={args.epochs},"
            f"SCHEDULER=cosine,WEIGHT_DECAY={new_wd},MIXUP_ALPHA=0.2,NUM_WORKERS=8,SEED={seeds[0]} "
            f"slurm/train.slurm"
        )
        out = run(["bash", "-lc", submit_cmd])
        mixup_job_id = out.split()[-1]
        append_log(progress_log, f"Submitted downstream mixup rerun {exp_name} as job {mixup_job_id}")
        state, exit_code = wait_for_job(mixup_job_id)
        append_log(progress_log, f"Downstream mixup job {mixup_job_id} done: state={state} exit={exit_code}")
        if state != "COMPLETED":
            raise RuntimeError(f"Downstream mixup rerun failed: job={mixup_job_id}, state={state}, exit={exit_code}")

        eval_out = out_dir / "final_test_result_repro.json"
        eval_cmd = (
            f"cd {base} && source env/venv/bin/activate && export PYTHONPATH={base}:${{PYTHONPATH:-}} && "
            f"python -m src.evaluate --checkpoint {base}/checkpoints/{exp_name}/best.pt --split evaluation "
            f"--data-root {base}/data/raw --preprocess-stats {base}/summaries/preprocessing_stats.json --out {eval_out}"
        )
        run(["bash", "-lc", eval_cmd])
        repro_eval = json.loads(eval_out.read_text(encoding="utf-8"))
        decision["downstream_rerun"] = {
            "exp_name": exp_name,
            "job_id": mixup_job_id,
            "weight_decay": new_wd,
            "seed": seeds[0],
            "final_eval_accuracy": repro_eval["accuracy"],
            "final_eval_loss": repro_eval["loss"],
            "final_eval_json": str(eval_out),
        }
        (out_dir / "phasec_multiseed_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")

    note = (
        f"\n## Reproducibility Audit (Phase C Multi-Seed)\n"
        f"- Seeds: {seeds}\n"
        f"- wd_5e4 mean±std: {agg['wd_5e4']['mean_best_val_acc']:.6f} ± {agg['wd_5e4']['std_best_val_acc']:.6f}\n"
        f"- wd_1e4 mean±std: {agg['wd_1e4']['mean_best_val_acc']:.6f} ± {agg['wd_1e4']['std_best_val_acc']:.6f}\n"
        f"- Winner: {winner} ({new_wd})\n"
        f"- Previous best WD: {old_wd}\n"
        f"- WD changed: {changed}\n"
    )
    for rp in [base / "reports" / "final_results_summary.md", base / "reports" / "assignment_experiment_comprehensive_summary.md"]:
        with open(rp, "a", encoding="utf-8") as f:
            f.write("\n" + note + "\n")

    append_log(progress_log, f"Decision complete. Winner={winner}, changed={changed}")


if __name__ == "__main__":
    main()
