import csv
import json
from pathlib import Path

base = Path('/home/msai/prithvi005/deepLearning/assignment')
report_path = base / 'reports' / 'assignment_experiment_comprehensive_summary.md'
exp_rows = list(csv.DictReader(open(base / 'summaries/experiment_table.csv', encoding='utf-8')))
best_cfg = json.load(open(base / 'summaries/best_config.json', encoding='utf-8'))
final_test = json.load(open(base / 'summaries/final_test_result.json', encoding='utf-8'))

lines = []
lines.append('## One-Page Summary Table')
lines.append('')
lines.append('| Item | Value |')
lines.append('|---|---|')
lines.append('| Dataset Split Sizes | train=9866, val=3430, eval=3347 |')
lines.append('| Model Init | EfficientNet-B0 with `weights=None` (random init) |')
lines.append('| Optimizer/Loss | SGD (momentum=0.9), CrossEntropyLoss |')
lines.append('| Input/Augmentation | 100x100, RandomHorizontalFlip(0.5), RandomCrop(pad=12) |')
lines.append('| Total Experiments | 8 |')
lines.append('| Best LR (Phase A) | 0.025 |')
lines.append('| Best Scheduler (Phase B) | cosine |')
lines.append('| Best Weight Decay (Phase C) | 5e-4 |')
lines.append('| Mixup (Phase D) | alpha=0.2 |')
lines.append(f"| Final Chosen Config | lr={best_cfg['lr']}, scheduler={best_cfg['scheduler']}, wd={best_cfg['weight_decay']}, mixup={best_cfg['mixup_alpha']} |")
lines.append(f"| Final Eval Accuracy | {float(final_test['accuracy']):.6f} |")
lines.append(f"| Final Eval Loss | {float(final_test['loss']):.6f} |")
lines.append('')
lines.append('| Experiment | Phase | Best Val Acc | Final Val Acc | Runtime (s) |')
lines.append('|---|---|---:|---:|---:|')
for r in exp_rows:
    lines.append(
        f"| {r['name']} | {r['phase']} | {float(r['best_val_acc']):.6f} | {float(r['final_val_acc']):.6f} | {float(r['runtime_seconds']):.2f} |"
    )
lines.append('')
new_section = '\n'.join(lines).rstrip() + '\n\n'

content = report_path.read_text(encoding='utf-8')
if '## One-Page Summary Table' in content:
    before, _, after = content.partition('## One-Page Summary Table')
    split_after = after.split('\n## ', 1)
    if len(split_after) == 2:
        tail = '## ' + split_after[1]
    else:
        tail = ''
    new_content = before.rstrip() + '\n\n' + new_section + tail
else:
    parts = content.split('\n', 2)
    if len(parts) >= 3:
        new_content = parts[0] + '\n\n' + new_section + parts[1] + '\n' + parts[2]
    else:
        new_content = content.rstrip() + '\n\n' + new_section

report_path.write_text(new_content, encoding='utf-8')
print('updated', report_path)
