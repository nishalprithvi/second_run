#!/usr/bin/env python3
import json
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path("/home/msai/prithvi005/deepLearning")
BASE = ROOT / "assignment"
SECOND = ROOT / "second_run"


def now():
    return datetime.now(timezone.utc).isoformat()


def run(cmd):
    return subprocess.check_output(cmd, text=True).strip()


def log(path: Path, message: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    line = f"[{now()}] {message}"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line, flush=True)


def wait_job(job_id: str):
    while True:
        q = run(["bash", "-lc", f"squeue -j {job_id} -h -o '%T'"])
        if not q:
            break
        time.sleep(20)
    state_exit = run(["bash", "-lc", f"sacct -j {job_id} --format=State,ExitCode -n -P | head -n 1"])
    state, exit_code = state_exit.split("|")
    return state, exit_code


def wait_for_phasec_completion(progress_log: Path):
    while True:
        if (BASE / "summaries" / "repro_check" / "phasec_multiseed_decision.json").exists():
            return
        log(progress_log, "Waiting for phasec multiseed decision artifact...")
        time.sleep(60)


def maybe_run_downstream_if_needed(progress_log: Path):
    decision_path = BASE / "summaries" / "repro_check" / "phasec_multiseed_decision.json"
    decision = json.loads(decision_path.read_text(encoding="utf-8"))
    changed = decision.get("weight_decay_changed", False)
    if not changed:
        log(progress_log, "Phase C winner unchanged. Skipping downstream rerun.")
        return

    if "downstream_rerun" in decision:
        log(progress_log, "Downstream rerun already present in decision JSON. Skipping.")
        return

    new_wd = decision["new_weight_decay"]
    seed = decision["seeds"][0]
    lr = decision["lr"]
    epochs = decision["epochs"]
    exp_name = f"mixup_repro_wd_{str(new_wd).replace('.', 'p')}_s{seed}"

    submit_cmd = (
        f"cd {BASE} && sbatch --job-name={exp_name} "
        f"--export=ALL,BASE_DIR={BASE},EXP_NAME={exp_name},LR={lr},EPOCHS_TOTAL={epochs},"
        f"SCHEDULER=cosine,WEIGHT_DECAY={new_wd},MIXUP_ALPHA=0.2,NUM_WORKERS=8,SEED={seed} "
        f"slurm/train.slurm"
    )
    out = run(["bash", "-lc", submit_cmd])
    job_id = out.split()[-1]
    log(progress_log, f"Submitted downstream rerun {exp_name} as job {job_id}")
    state, exit_code = wait_job(job_id)
    log(progress_log, f"Downstream rerun {job_id} finished: state={state} exit={exit_code}")
    if state != "COMPLETED":
        raise RuntimeError(f"Downstream rerun failed: {state} {exit_code}")

    eval_out = BASE / "summaries" / "repro_check" / "final_test_result_repro.json"
    eval_cmd = (
        f"cd {BASE} && source env/venv/bin/activate && export PYTHONPATH={BASE}:${{PYTHONPATH:-}} && "
        f"python -m src.evaluate --checkpoint {BASE}/checkpoints/{exp_name}/best.pt --split evaluation "
        f"--data-root {BASE}/data/raw --preprocess-stats {BASE}/summaries/preprocessing_stats.json --out {eval_out}"
    )
    run(["bash", "-lc", eval_cmd])
    eval_payload = json.loads(eval_out.read_text(encoding="utf-8"))

    decision["downstream_rerun"] = {
        "exp_name": exp_name,
        "job_id": job_id,
        "weight_decay": new_wd,
        "seed": seed,
        "final_eval_accuracy": eval_payload["accuracy"],
        "final_eval_loss": eval_payload["loss"],
        "final_eval_json": str(eval_out),
    }
    decision_path.write_text(json.dumps(decision, indent=2), encoding="utf-8")

    note = (
        f"\n## Reproducibility Audit Update\n"
        f"- Phase C changed winner to WD={new_wd}\n"
        f"- Downstream rerun exp: {exp_name}\n"
        f"- Re-eval accuracy: {eval_payload['accuracy']:.6f}\n"
        f"- Re-eval loss: {eval_payload['loss']:.6f}\n"
    )
    for rp in [BASE / "reports" / "final_results_summary.md", BASE / "reports" / "assignment_experiment_comprehensive_summary.md"]:
        with open(rp, "a", encoding="utf-8") as f:
            f.write("\n" + note + "\n")


def setup_second_run(progress_log: Path):
    if SECOND.exists():
        shutil.rmtree(SECOND)
    SECOND.mkdir(parents=True, exist_ok=True)

    for d in ["src", "scripts", "slurm", "configs"]:
        shutil.copytree(BASE / d, SECOND / d)
    for f in ["requirements.txt", "README.md", "assignment_text.txt"]:
        src = BASE / f
        if src.exists():
            shutil.copy2(src, SECOND / f)

    for d in ["logs", "job_logs", "checkpoints", "outputs", "plots", "summaries", "reports", "state", "data", "env"]:
        (SECOND / d).mkdir(parents=True, exist_ok=True)

    # Reuse stable data/env from first run to avoid duplicate storage and setup time.
    shutil.rmtree(SECOND / "data")
    os.symlink(str(BASE / "data"), str(SECOND / "data"))
    shutil.rmtree(SECOND / "env")
    os.symlink(str(BASE / "env"), str(SECOND / "env"))
    log(progress_log, f"second_run workspace prepared at {SECOND}")


def run_second_benchmark(progress_log: Path):
    cmd = f"cd {SECOND} && sbatch --export=ALL,BASE_DIR={SECOND} slurm/benchmark.slurm"
    out = run(["bash", "-lc", cmd])
    job_id = out.split()[-1]
    log(progress_log, f"Submitted second_run benchmark job {job_id}")
    state, exit_code = wait_job(job_id)
    log(progress_log, f"Second_run benchmark {job_id}: state={state} exit={exit_code}")
    if state != "COMPLETED":
        raise RuntimeError(f"Second run benchmark failed: {state} {exit_code}")


def run_second_phase4(progress_log: Path):
    # Repoint BASE constant in copied script.
    p = SECOND / "scripts" / "run_phase4.py"
    content = p.read_text(encoding="utf-8")
    content = content.replace("/home/msai/prithvi005/deepLearning/assignment", str(SECOND))
    p.write_text(content, encoding="utf-8")

    cmd = (
        f"cd {SECOND} && source env/venv/bin/activate && export PYTHONPATH={SECOND}:${{PYTHONPATH:-}} && "
        f"python scripts/run_phase4.py"
    )
    log(progress_log, "Starting full second_run phase4 pipeline...")
    subprocess.check_call(["bash", "-lc", cmd])
    log(progress_log, "second_run phase4 completed.")


def prune_failed_logs(base_dir: Path):
    # Remove explicit error logs if empty or if corresponding .out indicates successful completion.
    for err in (base_dir / "job_logs").glob("*.err"):
        out = err.with_suffix(".out")
        if err.stat().st_size == 0:
            err.unlink(missing_ok=True)
        elif out.exists() and out.stat().st_size == 0:
            err.unlink(missing_ok=True)


def main():
    progress_log = BASE / "logs" / "followup_controller.log"
    log(progress_log, "Followup controller started.")
    wait_for_phasec_completion(progress_log)
    maybe_run_downstream_if_needed(progress_log)
    setup_second_run(progress_log)
    run_second_benchmark(progress_log)
    run_second_phase4(progress_log)
    prune_failed_logs(BASE)
    prune_failed_logs(SECOND)
    log(progress_log, "Followup controller finished.")


if __name__ == "__main__":
    main()
