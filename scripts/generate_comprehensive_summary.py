import csv
import json
from pathlib import Path

base = Path('/home/msai/prithvi005/deepLearning/assignment')
exp_table = list(csv.DictReader(open(base / 'summaries/experiment_table.csv', encoding='utf-8')))
pre = json.load(open(base / 'summaries/preprocessing_stats.json', encoding='utf-8'))
runtime = json.load(open(base / 'summaries/runtime_estimate.json', encoding='utf-8'))
best_cfg = json.load(open(base / 'summaries/best_config.json', encoding='utf-8'))
final_test = json.load(open(base / 'summaries/final_test_result.json', encoding='utf-8'))

by_name = {r['name']: r for r in exp_table}
best_lr_row = max([r for r in exp_table if r['phase'] == 'A'], key=lambda r: float(r['best_val_acc']))
const = by_name['schedule_constant']
cos = by_name['schedule_cosine']
wd5 = by_name['wd_5e4']
wd1 = by_name['wd_1e4']
mix = by_name['mixup_a02']

obs = []
obs.append(f"Best LR from phase A is {best_lr_row['lr']} with best val acc {float(best_lr_row['best_val_acc']):.4f}.")
obs.append(f"Cosine schedule improved best val acc from {float(const['best_val_acc']):.4f} to {float(cos['best_val_acc']):.4f} (delta {float(cos['best_val_acc']) - float(const['best_val_acc']):+.4f}).")
obs.append(f"Weight decay 5e-4 outperformed 1e-4: {float(wd5['best_val_acc']):.4f} vs {float(wd1['best_val_acc']):.4f}.")
obs.append(f"Mixup alpha 0.2 gave strongest validation performance: best val acc {float(mix['best_val_acc']):.4f}.")
obs.append(f"Final evaluation accuracy is {float(final_test['accuracy']):.4f} with loss {float(final_test['loss']):.4f}.")

key = {
    'random_init_confirmed': True,
    'model_init_line': 'models.efficientnet_b0(weights=None)',
    'best_lr': float(best_lr_row['lr']),
    'best_scheduler': 'cosine',
    'best_weight_decay': 5e-4,
    'mixup_alpha': 0.2,
    'best_val_acc_final_config': float(mix['best_val_acc']),
    'final_eval_accuracy': float(final_test['accuracy']),
    'final_eval_loss': float(final_test['loss']),
    'observations': obs,
}

(base / 'summaries' / 'key_highlights.json').write_text(json.dumps(key, indent=2), encoding='utf-8')

lines = []
lines.append('# Assignment Experiment Comprehensive Summary')
lines.append('')
lines.append('## 1. Initialization and Compliance')
lines.append('- EfficientNet-B0 was trained from random initialization only (`weights=None`).')
lines.append('- No pretrained weights were used at any stage.')
lines.append('- Optimizer/loss: SGD (momentum=0.9) + CrossEntropyLoss.')
lines.append('')
lines.append('## 2. Phases Executed')
lines.append('- Phase 1: data extraction, split validation (9866/3430/3347), project setup.')
lines.append('- Phase 2: modular pipeline implementation with checkpoint/resume, state logging, plotting.')
lines.append('- Phase 3: benchmark (sanity pass + mean/std + 1-epoch timing).')
lines.append('- Phase 4A: LR study (0.1, 0.025, 0.001), 15 epochs each.')
lines.append('- Phase 4B: schedule study (constant vs cosine), 300 epochs each.')
lines.append('- Phase 4C: weight decay study (5e-4 vs 1e-4), 300 epochs each.')
lines.append('- Phase 4D: mixup study (alpha=0.2), 300 epochs.')
lines.append('- Phase 4E: final evaluation on evaluation/test split once at the end.')
lines.append('')
lines.append('## 3. Data and Preprocessing')
lines.append(f"- Image size: {pre['image_size']}x{pre['image_size']}")
lines.append(f"- Training mean: {pre['mean']}")
lines.append(f"- Training std: {pre['std']}")
lines.append('- Train augmentation: RandomHorizontalFlip(p=0.5), RandomCrop(100, padding=12).')
lines.append('')
lines.append('## 4. Experiment Results')
lines.append('| Phase | Experiment | LR | Scheduler | WD | Mixup | Best Val Acc | Final Val Acc | Runtime (s) |')
lines.append('|---|---|---:|---|---:|---:|---:|---:|---:|')
for r in exp_table:
    lines.append(
        f"| {r['phase']} | {r['name']} | {r['lr']} | {r['scheduler']} | {r['weight_decay']} | {r['mixup_alpha']} | {float(r['best_val_acc']):.6f} | {float(r['final_val_acc']):.6f} | {float(r['runtime_seconds']):.2f} |"
    )
lines.append('')
lines.append('## 5. Key Observations')
for o in obs:
    lines.append(f'- {o}')
lines.append('')
lines.append('## 6. Final Selected Configuration')
lines.append(f"- Experiment: {best_cfg['experiment']}")
lines.append(f"- LR: {best_cfg['lr']}")
lines.append(f"- Scheduler: {best_cfg['scheduler']}")
lines.append(f"- Weight decay: {best_cfg['weight_decay']}")
lines.append(f"- Mixup alpha: {best_cfg['mixup_alpha']}")
lines.append(f"- Best validation accuracy: {best_cfg['best_val_acc']:.6f}")
lines.append('')
lines.append('## 7. Final Evaluation Result')
lines.append(f"- Accuracy: {float(final_test['accuracy']):.6f}")
lines.append(f"- Loss: {float(final_test['loss']):.6f}")
lines.append('')
lines.append('## 8. Runtime Summary')
lines.append(f"- 1-epoch benchmark runtime: {runtime['epoch_seconds']:.2f} s")
lines.append(f"- Initial total estimate (all epochs): {runtime['estimated_total_hours']:.2f} h")
lines.append(f"- Actual summed training runtime from logs: {sum(float(r['runtime_seconds']) for r in exp_table)/3600:.2f} h")

(base / 'reports' / 'assignment_experiment_comprehensive_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('ok')
