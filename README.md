# multi-task-reco

This repository includes performance and calibration anlysis of Multi-task recommendation models for CTR, CVR, and CTCVR tasks.

# Dataset

AliExpress-US dataset[1] is used. This dataset includes impression, click and conversion evnets of user's search result page.

Events that have same search_id value mean those events come from same search result. But this aspect only hold in train or test data internally. Which means, the same search_id in train and test data are not guarantee that those events come from same search result.

This repository used a preprocessed data from [MTReclib](tools/result_summarizer.py)[2].

## Data statistics

| - | Training data (raw) | Training data (after split) | Validation set | Test set |
| --- | --- | --- | --- |
| # rows | 19,932,049 | 17,938,048 | 1,994,001 | 7,460,564 |
| # searchIDs | 1,331,232 | 1,198,017 | 133,215 | 497,153 |
| # clicks | 289,063 | 259,890 | 29,173 | 160,545 |
| # conversions | 6,963 | 6,275 | 688 | 3,867 |
| CTR | 0.01450 | 0.01449 | 0.01463 | 0.02152 |
| CVR | 0.02409 | 0.02414 | 0.02358 | 0.02409 |
| CTCVR | 0.00035 | 0.00035 | 0.00035 | 0.00052 | 

- Since AliExpress dataset doesn't have validation set, I made them by split 10% of training data. To make the validation set, I splitted the data by search_id, not by row. So, there are no search_id intersection between training data and validation set.
    - The search_id list of the validation set is: [link](https://github.com/lancifollia/multi-task-reco/blob/main/data/splits/us_validation_search_ids.txt).
- There are **test-period CTR shift**. The averaged CTR of training-data is about 1.45%, while test-set's is about 2.15%. There is no difference in CVR.
- For more details about dataset, see [EDA notebook](https://github.com/lancifollia/multi-task-reco/blob/main/notebooks/00_data_exploration.ipynb).

# Models

5 models are tests:
- SingleTaskMLP
- SharedBottom
- ESMM [3]
- MMoE [4]
- PLE [5]

# Evaluation and analysis

- AUC comparisons between CTR, CVR, and CTCVR tasks with 5-random-seed runs.
- Calibration analysis
    - Before calibration ([notebook](https://github.com/lancifollia/multi-task-reco/blob/main/notebooks/04_calibration_analysis.ipynb))
    - After Platt scaling ([notebook](https://github.com/lancifollia/multi-task-reco/blob/main/notebooks/05_platt_scaling.ipynb))

# Results

This repository used AliExpress-US dataset only.

The AUC scores are picked from the best epoch for each run. The best epoch is selected by the lowest validation logloss for single task model, and lowest averaged validation logloss for multi-tasks. For multi-task model, I'm not sure that this selecting method is the best approach. Because the validation loss of CTR task is much larger than CTCVR task, so the contribution of CTCVR task for selecting the best epoch is smaller than I expected. I think this point needs to be developed.

The bootstrapping runs 1,000 iterations and checks AUC differences on 95% confidence level.

For CVR task evaluation, only clicked events used. (All conversioned events are also clicked.)

## AUC

| Model | Task | Mean (5-seed runs) | SD (5-seed runs) |
| --- | --- | --- | --- |
| SingleTaskMLP | CTR | 0.704624 | 0.00258 |
| SingleTaskMLP | CTCVR | 0.864522 | 0.00129 |
| SingleTaskMLP | CVR | 0.809237 | 0.002701 |
| SingleTaskMLP | CTRxCVR | 0.856863 | 0.004383 |
| SharedBottom | CTR | 0.702562 | 0.001581 |
| SharedBottom | CTCVR | 0.863085 | 0.006984 |
| MMoE | CTR | 0.704553 | 0.001961 |
| MMoE | CTCVR | 0.868122 | 0.008105 |
| PLE | CTR | 0.704885 | 0.003430 |
| PLE | CTCVR | 0.869193 | 0.006994 |
| ESMM | CTR | 0.704788 | 0.002318 |
| ESMM | CVR | 0.825045 | 0.001202 |
| ESMM | CTRxCVR | 0.864173 | 0.005407 |

- When I compare model performance by mean+SD, there is no performance difference between models in CTR and CTCVR tasks.
- In CVR task, ESMM significantly beats SingleTaskMLP.
- Reproduction of MTReclib's result:
    - CTR and CTCVR results of SingleTaskMLP, ShareBottom, MMoE, PLE can be compared with MTReclib's results.
    - 7 or 8 results are close to MTReclib's nubmers. PLE CTR (0.7049 vs. 0.7138) is a gap.
    - CVR task and ESMM model are excluded to compare, because they are not experimented on the repo.

| Comparison | difference | boot 97.5th | boot 2.5th | z | verdict |
| --- | --- | --- | --- | --- | --- |
| CTR: MMoE − SingleTaskMLP | -0.000071 | 0.000121 | -0.000253 | -0.05 | no difference |
| CTR: PLE − SingleTaskMLP | 0.000261 | 0.000424 | 0.000113 | 0.14 | no difference |
| CTCVR: MMoE − SingleTaskMLP | 0.0036 | 0.006269 | 0.001221 | 0.93 | not significant |
| CTCVR: PLE − SingleTaskMLP | 0.004671 | 0.007564 | 0.002138 | 1.35 | not significant |
| CTR: MMoE − SharedBottom | 0.001991 | 0.002142 | 0.001844 | 1.76 | not significant |
| CTR: PLE − SharedBottom | 0.002323 | 0.002496 | 0.002162 | 1.37 | not significant |
| CTCVR: MMoE − SharedBottom | 0.005037 | 0.00749 | 0.002815 | 1.02 | not significant |
| CTCVR: PLE − SharedBottom | 0.006108 | 0.007998 | 0.004158 | 1.35 | not significant |
| **CVR: ESMM − SingleTaskMLP** | 0.015808 | 0.020382 | 0.011642 | **6.10** | **significant** |
| **CTR x CVR: ESMM − SingleTaskMLP** | 0.00731 | 0.009651 | 0.005025 | **2.20** | **borderline** |

- ESMM's CTCVR is 0.00731 higher than multiplying the separately trained CTR and CVR models (z ≈ 2.2). With only 5 seeds per model, the 95% confidence level threshold is about 2.3 (t-distribution, ~8 degrees of freedom), so this is inconclusive. By contrast, ESMM's CVR AUC on clicked impressions is clearly higher than the SingleTaskMLP (z ≈ 6.1).
- Other comparisons show there are no differences.
- You can see more details in [here](https://github.com/lancifollia/multi-task-reco/blob/main/etc/bootstrap_result.md).

## Calibration

There are two calibration analysis notebooks:
- Before calibration: [notebook](https://github.com/lancifollia/multi-task-reco/blob/main/notebooks/04_calibration_analysis.ipynb)
- After Platt scaling: [notebook](https://github.com/lancifollia/multi-task-reco/blob/main/notebooks/05_platt_scaling.ipynb)

Since there are test-period shift in CTR (more details in the first notebook), CTR and CTCVR raw predictions of all models under-predict, with PCOC of about 0.62 to 0.71.

This issue can't be fixed by calbrating on validation set, because the validation set comes from training data.

Platt scaling reduces seed-to-seed SD of PCOC by up to 9x. (more detials in the second notebook)

# Reproduce the results

```sh
# set-up
clone https://github.com/lancifollia/multi-task-reco.git
cd multi-task-reco
uv sync

# set the AliExpress-US dataset to ./data directory.

# 5-seed runs (train models for 5 randomm seeds)
sh scripts/run_all.sh

# average and SD of scores
uv run python tools/result_summarizer.py

# bootstrap confidence interval
sh scripts/run_bootstrap.sh

# Platt scaling
sh scripts/run_make_calibrations.sh
```

# References

[1] Improving multi-scenario learning to rank in e-commerce by exploiting task relationships in the label space, Pengcheng Li, et al., 2020.

[2] Multi-task Recommendation in PyTorch [github](https://github.com/easezyc/Multitask-Recommendation-Library)

[3] Entire Space Multi-Task Model: An Effective Approach for Estimating Post-Click Conversion Rate, Xiao Ma et al., 2018.

[4] Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts, Jiaqi Ma et al. 2018.

[5] Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations, Hongyang Tan et al. 2020.

