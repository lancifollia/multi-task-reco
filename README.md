# Multi-task reco

This repository compares the performance and calibration of multi-task recommendation models for CTR, CVR, and CTCVR tasks.

## Key findings

- **ESMM beats a single-task CVR model** on clicked impressions by +0.016 AUC (z ≈ 6.1).
- **On CTR and CTCVR, SharedBottom, MMoE, PLE, and single-task models are not statistically distinguishable**: the differences between them are no bigger than the differences from retraining the same model with another seed.
- **Training noise dominates**: for CTR, the seed-to-seed standard error is 15-24x the test set bootstrap standard error. 
- **The test period has about a 1.5x higher CTR than the training period**, so every model under-predicts (PCOC ≈ 0.7). Platt scaling on the validation set can't fix this shift, but it cuts the seed-to-seed PCOC standard deviation by up to 9x.

## Dataset

The AliExpress-US dataset [1] is used. This dataset includes impression, click and conversion events from users' search result pages.

Events with the same search_id come from the same search result page. This holds only within the training data or within the test data: the same search_id in both files doesn't mean the same search.

This repository uses the preprocessed data from [MTReclib](https://github.com/easezyc/Multitask-Recommendation-Library)[2].

### Data statistics

| - | Training data (raw) | Training data (after split) | Validation set | Test set |
| --- | --- | --- | --- | --- |
| # rows | 19,932,049 | 17,938,048 | 1,994,001 | 7,460,564 |
| # searchIDs | 1,331,232 | 1,198,017 | 133,215 | 497,153 |
| # clicks | 289,063 | 259,890 | 29,173 | 160,545 |
| # conversions | 6,963 | 6,275 | 688 | 3,867 |
| CTR | 0.01450 | 0.01449 | 0.01463 | 0.02152 |
| CVR | 0.02409 | 0.02414 | 0.02358 | 0.02409 |
| CTCVR | 0.00035 | 0.00035 | 0.00035 | 0.00052 | 

- Since the AliExpress dataset has no validation set, I split off 10% of the training data by search_id (not by row), so no search_id appears in both sets.
    - The search_id list of the validation set is: [link](data/splits/us_validation_search_ids.txt).
- There is a **test-period CTR shift**. The averaged CTR of training-data is about 1.45%, while test-set's is about 2.15%. There is no difference in CVR.
- For more details about dataset, see [EDA notebook](notebooks/00_data_exploration.ipynb).

## Models

Five models are tested:
- SingleTaskMLP
- SharedBottom
- ESMM [3]
- MMoE [4]
- PLE [5]

### Training setup
The model architecture sizes are matched to MTReclib: 128-dim embeddings, bottom MLP 512-256, towers 128-64, 8 experts for MMoE, 4 shared and 4 task-specific experts for PLE.

Adam with lr 1e-3, batch 2048, 50 epochs.

Epoch selection by the best validation log loss, which differs from MTReclib's selection rule (pick best test AUC with patience 2).

## Results

This repository used AliExpress-US dataset only.

The AUC scores are picked from the best epoch for each run. The best epoch is selected by the lowest validation logloss for single task model, and lowest averaged validation logloss for multi-tasks. For multi-task model, this selection rule may not be ideal: the CTR validation loss is much larger than the CTCVR loss, so CTCVR has little influence on which epoch is chosen.

The bootstrapping runs 1,000 iterations and checks AUC differences on 95% confidence level.

For CVR task evaluation, only clicked impressions are used (every conversion is also a click)

### AUC

| Model | Task | Mean (5-seed runs) | SD (5-seed runs) |
| --- | --- | --- | --- |
| SingleTaskMLP | CTR | 0.7046 | 0.0026 |
| SingleTaskMLP | CTCVR | 0.8645 | 0.0013 |
| SingleTaskMLP | CVR | 0.8092 | 0.0027 |
| SingleTaskMLP | CTRxCVR | 0.8569 | 0.0044 |
| SharedBottom | CTR | 0.7026 | 0.0016 |
| SharedBottom | CTCVR | 0.8631 | 0.0070 |
| MMoE | CTR | 0.7046 | 0.0020 |
| MMoE | CTCVR | 0.8681 | 0.0081 |
| PLE | CTR | 0.7049 | 0.0034 |
| PLE | CTCVR | 0.8692 | 0.0070 |
| ESMM | CTR | 0.7048 | 0.0023 |
| ESMM | CVR | 0.8250 | 0.0012 |
| ESMM | CTRxCVR | 0.8642 | 0.0054 |

- On the CVR task, ESMM significantly beats SingleTaskMLP.
- The SingleTaskMLP "CTRxCVR" is the product of the separately trained CTR and CVR models.

| Comparison | difference | bootstrap 2.5th | bootstrap 97.5th | z | verdict |
| --- | --- | --- | --- | --- | --- |
| CTR: MMoE − SingleTaskMLP | -0.000071 | -0.000253 | 0.000121 | -0.05 | not significant |
| CTR: PLE − SingleTaskMLP | 0.000261 | 0.000113 | 0.000424 | 0.14 | not significant |
| CTCVR: MMoE − SingleTaskMLP | 0.0036 | 0.001221 | 0.006269 | 0.93 | not significant |
| CTCVR: PLE − SingleTaskMLP | 0.004671 | 0.002138 | 0.007564 | 1.35 | not significant |
| CTR: MMoE − SharedBottom | 0.001991 | 0.001844 | 0.002142 | 1.76 | not significant |
| CTR: PLE − SharedBottom | 0.002323 | 0.002162 | 0.002496 | 1.37 | not significant |
| CTCVR: MMoE − SharedBottom | 0.005037 | 0.002815 | 0.007490 | 1.02 | not significant |
| CTCVR: PLE − SharedBottom | 0.006108 | 0.004158 | 0.007998 | 1.35 | not significant |
| **CVR: ESMM − SingleTaskMLP** | 0.015808 | 0.011642 | 0.020382 | **6.10** | **significant** |
| **CTR x CVR: ESMM − SingleTaskMLP** | 0.00731 | 0.005025 | 0.009651 | **2.20** | **borderline** |

- Significance rule: `z = difference / sqrt(SE_boot^2 + SE_seed^2)`, and a difference counts as significnat if z > 2.3 (95% level, t-distribution with ~8 degrees of freedom). The bootstrap interval alone covers only test-set noise; training with 5 seeds adds much more.
- ESMM's CTCVR is 0.00731 higher than multiplying the separately trained CTR and CVR models (z ≈ 2.2 < 2.3). So this is inconclusive. By contrast, ESMM's CVR AUC on clicked impressions is clearly higher than the SingleTaskMLP (z ≈ 6.1 > 2.3).
- The other comparisons show there are no significant differences.
- More details: [bootstrap results](etc/bootstrap_result.md)

### Reproduction of MTReclib's result (for AliExpress-US dataset)

_`*` means MTReclib. `^` means this repo (with 5-seed runs)._

| Model | AUC (CTR)* | Logloss (CTR)* | AUC (CTCVR)* | Logloss (CTCVR)* | AUC (CTR)^ | Logloss (CTR)^ | AUC (CTCVR)^ | Logloss (CTCVR)^ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SingleTask MLP | 0.7061 | 0.1004 | 0.8637 | 0.00381 |  0.7046 ± 0.0026 | 0.1003 ± 0.0003 | 0.8645 ± 0.0013 | 0.00379 ± 0.00002 |
| Shared-Bottom | 0.7029 | 0.1008 | 0.8698 | 0.00381 |  0.7026 ± 0.0016 | 0.1007 ± 0.0004 | 0.8631 ± 0.0070 | 0.00380 ± 0.00004 |
| MMoE | 0.7043 | 0.1006 | 0.8758 | 0.00377 | 0.7046 ± 0.0020 | 0.1004 ± 0.0004 | 0.8681 ± 0.0081 | 0.00381 ± 0.00005 |
| PLE | 0.7138 | 0.0992 | 0.8675 | 0.00403 | 0.7049 ± 0.0034 | 0.1004 ± 0.0004 | 0.8692 ± 0.0070 | 0.00380 ± 0.00004 |

- CTR and CTCVR results of SingleTaskMLP, SharedBottom, MMoE, PLE can be compared with MTReclib's results.
- 7 of 8 AUC values are close to MTReclib's numbers. PLE CTR (0.7049 vs. 0.7138) is a gap.
- MTReclib picks the best epoch by best AUC on test set with patience 2, while I made a validation set from training data and pick the best epoch using the validation set.
- CVR and ESMM are excluded from this comparison because MTReclib's results table doesn't include them.

### Calibration

There are two calibration analysis notebooks:
- [Before calibration](notebooks/04_calibration_analysis.ipynb)
- [After Platt scaling](notebooks/05_platt_scaling.ipynb)

Because of the test-period CTR shift (more details in the first notebook), CTR and CTCVR raw predictions of all models under-predict. Test PCOC is 0.70 to 0.72 for CTR, and 0.62-0.71 for CTCVR.

Calibrating on the validation set can't fix this, because it comes from the training period.

Platt scaling reduces seed-to-seed SD of PCOC by up to 9x. (more details in the second notebook)

## Reproduce the results

```sh
# set-up
git clone https://github.com/lancifollia/multi-task-reco.git
cd multi-task-reco
uv sync

# you can get the data from https://github.com/easezyc/Multitask-Recommendation-Library#datasets
# set the preprocessed data to data/AliExpress_US/train.csv, test.csv

# (optional) for precise reproducibility, set TRITON_DEFAULT_FP_FUSION to 1 
export TRITON_DEFAULT_FP_FUSION=1

# 5-seed runs (train models for 5 random seeds)
sh scripts/run_all.sh

# average and SD of scores
uv run python tools/result_summarizer.py

# bootstrap confidence interval
sh scripts/run_bootstrap.sh

# Platt scaling
sh scripts/run_make_calibrations.sh
```

## References

[1] Improving multi-scenario learning to rank in e-commerce by exploiting task relationships in the label space, Pengcheng Li, et al., 2020.

[2] Multi-task Recommendation in PyTorch [github](https://github.com/easezyc/Multitask-Recommendation-Library)

[3] Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate, Xiao Ma et al., 2018.

[4] Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts, Jiaqi Ma et al. 2018.

[5] Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations, Hongyan Tang et al. 2020.
