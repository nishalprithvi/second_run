# Assignment Experiment Comprehensive Summary (Second Run)

## 1. Initialization and Compliance
- EfficientNet-B0 was trained from random initialization only ().
- No pretrained weights were used at any stage.
- Optimizer/loss: SGD (momentum=0.9) + CrossEntropyLoss.

## 2. Phases Executed
- Phase 1: data extraction, split validation (9866/3430/3347), project setup.
- Phase 2: modular pipeline implementation with checkpoint/resume, state logging, plotting.
- Phase 3: benchmark (sanity pass + mean/std + 1-epoch timing).
- Phase 4A: LR study (0.1, 0.025, 0.001), 15 epochs each.
- Phase 4B: schedule study (constant vs cosine), 300 epochs each.
- Phase 4C: weight decay study (5e-4 vs 1e-4), 300 epochs each.
- Phase 4D: mixup study (alpha=0.2), 300 epochs.
- Phase 4E: final evaluation on evaluation/test split once at the end.

## 3. Data and Preprocessing
- Image size: 100x100
- Training mean: [0.5547688007354736, 0.45078638195991516, 0.34349215030670166]
- Training std: [0.26532840728759766, 0.2677094638347626, 0.2748994529247284]
- Train augmentation: RandomHorizontalFlip(p=0.5), RandomCrop(100, padding=12).

## 4. Experiment Results
| Phase | Experiment | LR | Scheduler | WD | Mixup | Best Val Acc | Final Val Acc | Runtime (s) |
|---|---|---:|---|---:|---:|---:|---:|---:|
| A | lr_0p1 | 0.1 | none | 0.0 | 0.0 | 0.530904 | 0.504373 | 197.48 |
| A | lr_0p025 | 0.025 | none | 0.0 | 0.0 | 0.532653 | 0.522741 | 196.57 |
| A | lr_0p001 | 0.001 | none | 0.0 | 0.0 | 0.441399 | 0.441399 | 196.81 |
| B | schedule_constant | 0.025 | none | 0.0 | 0.0 | 0.719534 | 0.618659 | 3919.60 |
| B | schedule_cosine | 0.025 | cosine | 0.0 | 0.0 | 0.726822 | 0.713411 | 3867.96 |
| C | wd_5e4 | 0.025 | cosine | 0.0005 | 0.0 | 0.783673 | 0.770554 | 4068.00 |
| C | wd_1e4 | 0.025 | cosine | 0.0001 | 0.0 | 0.746939 | 0.724198 | 3918.13 |
| D | mixup_a02 | 0.025 | cosine | 0.0005 | 0.2 | 0.800875 | 0.792711 | 4013.75 |

## 5. Key Observations
- Best LR from phase A is 0.025 with best val acc 0.5327.
- Cosine schedule improved best val acc from 0.7195 to 0.7268 (delta +0.0073).
- Weight decay 5e-4 outperformed 1e-4: 0.7837 vs 0.7469.
- Mixup alpha 0.2 gave strongest validation performance: best val acc 0.8009.
- Final evaluation accuracy is 0.8255 with loss 0.6113.

## 6. Final Selected Configuration
- Experiment: mixup_a02
- LR: 0.025
- Scheduler: cosine
- Weight decay: 0.0005
- Mixup alpha: 0.2
- Best validation accuracy: 0.800875

## 7. Final Evaluation Result
- Accuracy: 0.825515
- Loss: 0.611337

## 8. Runtime Summary
- 1-epoch benchmark runtime: 16.47 s
- Initial total estimate (all epochs): 7.07 h
- Actual summed training runtime from logs: 5.66 h
