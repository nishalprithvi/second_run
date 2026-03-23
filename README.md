# AI6103 Assignment Experiment Package

This directory contains the complete AI6103 training pipeline and results for Food-11 using EfficientNet-B0.

## Key Compliance
- Model: `torchvision.models.efficientnet_b0(weights=None)` (random initialization, no pretrained weights)
- Optimizer: SGD with momentum `0.9`
- Loss: CrossEntropyLoss
- Input: resized to `100x100`
- Augmentation: RandomHorizontalFlip(`p=0.5`), RandomCrop(`padding=12`)
- Split policy: validation used for tuning, test/evaluation used once at end

## Dataset
- Location: `data/raw/`
- Training images: `9866`
- Validation images: `3430`
- Evaluation images: `3347`

## Reproducibility
- Environment lock: `env/requirements_lock.txt`
- Runtime benchmark: `summaries/runtime_estimate.json`
- Preprocessing stats: `summaries/preprocessing_stats.json`
- State tracking: `state/assignment_state.json`
- Progress log: `logs/phase4_progress.log`

## Main Outputs
- Experiment table: `summaries/experiment_table.csv`
- Best config: `summaries/best_config.json`
- Final test result: `summaries/final_test_result.json`
- Final report: `reports/final_results_summary.md`
- Curves and mixup PDF: `plots/`

## Final Selected Configuration
From `summaries/best_config.json`:
- Experiment: `mixup_a02`
- Learning rate: `0.025`
- Scheduler: `cosine`
- Weight decay: `5e-4`
- Mixup alpha: `0.2`

## Final Evaluation Result
From `summaries/final_test_result.json`:
- Accuracy: `0.8165521362414102`
- Loss: `0.639497444794931`

## Slurm Scripts
- Benchmark: `slurm/benchmark.slurm`
- Training/Resume: `slurm/train.slurm`

## Code Entry Points
- Training: `src/train.py`
- Benchmark: `src/benchmark.py`
- Evaluation: `src/evaluate.py`
- Plotting: `src/plotting.py`
- Mixup PDF: `src/mixup_plot.py`
- Sequential orchestration: `scripts/run_phase4.py`
