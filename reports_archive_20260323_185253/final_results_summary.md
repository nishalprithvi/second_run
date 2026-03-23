# AI6103 Final Results Summary

## Best LR
- Best LR: 0.025 (exp: lr_0p025, best val acc: 0.5326530612244897)

## Schedule Comparison
- Constant: 0.719533527696793
- Cosine: 0.7268221574344024
- Chosen: cosine

## Weight Decay Comparison
- wd=5e-4 best val acc: 0.7836734693877551
- wd=1e-4 best val acc: 0.746938775510204
- Chosen wd: 0.0005

## Mixup Impact
- Mixup alpha 0.2 best val acc: 0.8008746355685131

## Final Chosen Config
- experiment: mixup_a02
- lr: 0.025
- scheduler: cosine
- weight decay: 0.0005
- mixup alpha: 0.2

## Final Test Accuracy
- evaluation split accuracy: 0.825515386913654
- evaluation split loss: 0.6113372510997509
