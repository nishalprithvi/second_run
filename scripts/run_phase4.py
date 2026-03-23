#!/usr/bin/env python3
import csv
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

BASE = Path('/home/msai/prithvi005/deepLearning/second_run')
LOG = BASE / 'logs' / 'phase4_progress.log'
EXP_TABLE = BASE / 'summaries' / 'experiment_table.csv'
BEST_CFG = BASE / 'summaries' / 'best_config.json'
FINAL_TEST = BASE / 'summaries' / 'final_test_result.json'

EXPERIMENTS = [
    {'name': 'lr_0p1', 'lr': 0.1, 'epochs': 15, 'scheduler': 'none', 'wd': 0.0, 'mixup': 0.0, 'phase': 'A'},
    {'name': 'lr_0p025', 'lr': 0.025, 'epochs': 15, 'scheduler': 'none', 'wd': 0.0, 'mixup': 0.0, 'phase': 'A'},
    {'name': 'lr_0p001', 'lr': 0.001, 'epochs': 15, 'scheduler': 'none', 'wd': 0.0, 'mixup': 0.0, 'phase': 'A'},
    {'name': 'schedule_constant', 'lr': None, 'epochs': 300, 'scheduler': 'none', 'wd': 0.0, 'mixup': 0.0, 'phase': 'B'},
    {'name': 'schedule_cosine', 'lr': None, 'epochs': 300, 'scheduler': 'cosine', 'wd': 0.0, 'mixup': 0.0, 'phase': 'B'},
    {'name': 'wd_5e4', 'lr': None, 'epochs': 300, 'scheduler': 'cosine', 'wd': 5e-4, 'mixup': 0.0, 'phase': 'C'},
    {'name': 'wd_1e4', 'lr': None, 'epochs': 300, 'scheduler': 'cosine', 'wd': 1e-4, 'mixup': 0.0, 'phase': 'C'},
    {'name': 'mixup_a02', 'lr': None, 'epochs': 300, 'scheduler': 'cosine', 'wd': None, 'mixup': 0.2, 'phase': 'D'},
]


def now():
    return datetime.now(timezone.utc).isoformat()


def run(cmd):
    return subprocess.check_output(cmd, text=True).strip()


def log(msg):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f'[{now()}] {msg}'
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')
    print(line, flush=True)


def wait_for_job(job_id: str):
    while True:
        sq = run(['bash', '-lc', f"squeue -j {job_id} -h -o '%T'"])
        if not sq:
            break
        time.sleep(20)
    out = run(['bash', '-lc', f'sacct -j {job_id} --format=State,ExitCode -n -P | head -n 1'])
    state, exit_code = out.split('|')
    return state, exit_code


def latest_metrics(exp_name: str):
    csv_path = BASE / 'logs' / f'{exp_name}_metrics.csv'
    if not csv_path.exists():
        raise RuntimeError(f'Missing metrics csv: {csv_path}')
    with open(csv_path, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise RuntimeError(f'No rows in {csv_path}')
    val_accs = [float(r['val_acc']) for r in rows]
    final = rows[-1]
    return {
        'metrics_csv': str(csv_path),
        'epochs_logged': len(rows),
        'best_val_acc': max(val_accs),
        'final_val_acc': float(final['val_acc']),
        'runtime_seconds': sum(float(r['epoch_seconds']) for r in rows),
    }


def append_experiment_row(exp, stats):
    EXP_TABLE.parent.mkdir(parents=True, exist_ok=True)
    write_header = not EXP_TABLE.exists()
    with open(EXP_TABLE, 'a', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                'phase', 'name', 'lr', 'epochs', 'scheduler', 'weight_decay', 'mixup_alpha',
                'best_val_acc', 'final_val_acc', 'runtime_seconds', 'metrics_csv', 'checkpoint_best',
            ],
        )
        if write_header:
            w.writeheader()
        w.writerow(
            {
                'phase': exp['phase'],
                'name': exp['name'],
                'lr': exp['lr'],
                'epochs': exp['epochs'],
                'scheduler': exp['scheduler'],
                'weight_decay': exp['wd'],
                'mixup_alpha': exp['mixup'],
                'best_val_acc': stats['best_val_acc'],
                'final_val_acc': stats['final_val_acc'],
                'runtime_seconds': stats['runtime_seconds'],
                'metrics_csv': stats['metrics_csv'],
                'checkpoint_best': str(BASE / 'checkpoints' / exp['name'] / 'best.pt'),
            }
        )


def completed_experiments():
    if not EXP_TABLE.exists():
        return set()
    with open(EXP_TABLE, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return {r['name'] for r in rows}


def submit_train(exp):
    export = (
        f"ALL,BASE_DIR={BASE},EXP_NAME={exp['name']},LR={exp['lr']},EPOCHS_TOTAL={exp['epochs']},"
        f"SCHEDULER={exp['scheduler']},WEIGHT_DECAY={exp['wd']},MIXUP_ALPHA={exp['mixup']},NUM_WORKERS=8"
    )
    out = run(['bash', '-lc', f"cd {BASE} && sbatch --job-name={exp['name']} --export={export} slurm/train.slurm"])
    return out.split()[-1]


def choose_best_lr():
    with open(EXP_TABLE, 'r', encoding='utf-8') as f:
        table = list(csv.DictReader(f))
    lr_rows = [r for r in table if r['phase'] == 'A']
    best = max(lr_rows, key=lambda r: float(r['best_val_acc']))
    return float(best['lr'])


def choose_best_schedule():
    with open(EXP_TABLE, 'r', encoding='utf-8') as f:
        table = list(csv.DictReader(f))
    rows = [r for r in table if r['phase'] == 'B']
    best = max(rows, key=lambda r: float(r['best_val_acc']))
    return best['scheduler']


def choose_best_wd():
    with open(EXP_TABLE, 'r', encoding='utf-8') as f:
        table = list(csv.DictReader(f))
    rows = [r for r in table if r['phase'] == 'C']
    best = max(rows, key=lambda r: float(r['best_val_acc']))
    return float(best['weight_decay'])


def ensure_plot(exp):
    metrics_csv = BASE / 'logs' / f"{exp['name']}_metrics.csv"
    run([
        'bash',
        '-lc',
        (
            f"cd {BASE} && source env/venv/bin/activate && export PYTHONPATH={BASE}:${{PYTHONPATH:-}} && "
            f"python -m src.plotting --metrics-csv {metrics_csv} --out-dir {BASE}/plots --title {exp['name']}"
        ),
    ])


def write_best_config_and_test_eval():
    with open(EXP_TABLE, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    best_mix = [r for r in rows if r['phase'] == 'D'][0]
    best_cfg = {
        'selected_from': 'phase_D_mixup',
        'experiment': best_mix['name'],
        'lr': float(best_mix['lr']),
        'scheduler': best_mix['scheduler'],
        'weight_decay': float(best_mix['weight_decay']),
        'mixup_alpha': float(best_mix['mixup_alpha']),
        'checkpoint': best_mix['checkpoint_best'],
        'best_val_acc': float(best_mix['best_val_acc']),
    }
    BEST_CFG.parent.mkdir(parents=True, exist_ok=True)
    BEST_CFG.write_text(json.dumps(best_cfg, indent=2), encoding='utf-8')

    run([
        'bash',
        '-lc',
        (
            f"cd {BASE} && source env/venv/bin/activate && export PYTHONPATH={BASE}:${{PYTHONPATH:-}} && "
            f"python -m src.evaluate --checkpoint {best_cfg['checkpoint']} --split evaluation "
            f"--data-root {BASE}/data/raw --preprocess-stats {BASE}/summaries/preprocessing_stats.json "
            f"--out {FINAL_TEST}"
        ),
    ])


def write_report():
    with open(EXP_TABLE, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))

    a = [r for r in rows if r['phase'] == 'A']
    b = [r for r in rows if r['phase'] == 'B']
    c = [r for r in rows if r['phase'] == 'C']
    d = [r for r in rows if r['phase'] == 'D']

    best_a = max(a, key=lambda r: float(r['best_val_acc']))
    best_b = max(b, key=lambda r: float(r['best_val_acc']))
    best_c = max(c, key=lambda r: float(r['best_val_acc']))
    best_d = d[0]

    final_test = json.loads(FINAL_TEST.read_text(encoding='utf-8'))

    const_b = [r for r in b if r['scheduler'] == 'none'][0]
    cosine_b = [r for r in b if r['scheduler'] == 'cosine'][0]
    wd_5e4 = [r for r in c if r['name'] == 'wd_5e4'][0]
    wd_1e4 = [r for r in c if r['name'] == 'wd_1e4'][0]

    report = f"""# AI6103 Final Results Summary

## Best LR
- Best LR: {best_a['lr']} (exp: {best_a['name']}, best val acc: {best_a['best_val_acc']})

## Schedule Comparison
- Constant: {const_b['best_val_acc']}
- Cosine: {cosine_b['best_val_acc']}
- Chosen: {best_b['scheduler']}

## Weight Decay Comparison
- wd=5e-4 best val acc: {wd_5e4['best_val_acc']}
- wd=1e-4 best val acc: {wd_1e4['best_val_acc']}
- Chosen wd: {best_c['weight_decay']}

## Mixup Impact
- Mixup alpha 0.2 best val acc: {best_d['best_val_acc']}

## Final Chosen Config
- experiment: {best_d['name']}
- lr: {best_d['lr']}
- scheduler: {best_d['scheduler']}
- weight decay: {best_d['weight_decay']}
- mixup alpha: {best_d['mixup_alpha']}

## Final Test Accuracy
- evaluation split accuracy: {final_test['accuracy']}
- evaluation split loss: {final_test['loss']}
"""
    (BASE / 'reports' / 'final_results_summary.md').write_text(report, encoding='utf-8')


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    (BASE / 'summaries').mkdir(parents=True, exist_ok=True)
    (BASE / 'plots').mkdir(parents=True, exist_ok=True)

    run(['bash', '-lc', f'cd {BASE} && source env/venv/bin/activate && pip install scipy >/dev/null'])

    for idx, exp in enumerate(EXPERIMENTS):
        done = completed_experiments()
        if exp['name'] in done:
            log(f"Skipping {exp['name']} (already completed)")
            continue

        if exp['phase'] == 'B' and exp['lr'] is None:
            exp['lr'] = choose_best_lr()
        if exp['phase'] == 'C' and exp['lr'] is None:
            exp['lr'] = choose_best_lr()
        if exp['phase'] == 'D':
            if exp['lr'] is None:
                exp['lr'] = choose_best_lr()
            if exp['wd'] is None:
                exp['wd'] = choose_best_wd()
            exp['scheduler'] = 'cosine' if choose_best_schedule() == 'cosine' else 'none'

        next_exp = EXPERIMENTS[idx + 1]['name'] if idx + 1 < len(EXPERIMENTS) else 'final_test_eval'
        log(f"Submitting {exp['name']} (next: {next_exp})")

        jid = submit_train(exp)
        log(f"Submitted job {jid} for {exp['name']}")
        state, exit_code = wait_for_job(jid)
        log(f'Job {jid} finished: state={state}, exit={exit_code}')

        if state != 'COMPLETED':
            raise RuntimeError(f"Experiment failed: {exp['name']} job={jid} state={state} exit={exit_code}")

        stats = latest_metrics(exp['name'])
        append_experiment_row(exp, stats)
        ensure_plot(exp)

        log(
            f"RESULT {exp['name']} best_val_acc={stats['best_val_acc']:.6f} "
            f"final_val_acc={stats['final_val_acc']:.6f} runtime_sec={stats['runtime_seconds']:.2f} "
            f"metrics={stats['metrics_csv']} next={next_exp}"
        )

    if not FINAL_TEST.exists():
        run([
            'bash',
            '-lc',
            (
                f"cd {BASE} && source env/venv/bin/activate && export PYTHONPATH={BASE}:${{PYTHONPATH:-}} && "
                f"python -m src.mixup_plot --alpha 0.2 --out {BASE}/plots/mixup_beta_pdf.png"
            ),
        ])
        write_best_config_and_test_eval()
        write_report()
        log('Phase 4 complete, final test evaluation and report generated')


if __name__ == '__main__':
    main()
