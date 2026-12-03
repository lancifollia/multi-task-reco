import os
import sys
from collections import defaultdict

import pandas as pd
import numpy as np


EARLY_STOPPING_PATIENT = 2


def extract_best_epoch_by_test_auc_in_multitask(seed_dir_path):
    ctr_stat_df = pd.read_csv(os.path.join(seed_dir_path, 'eval_stats_CTR.csv'))
    ctcvr_stat_df = pd.read_csv(os.path.join(seed_dir_path, 'eval_stats_CTCVR.csv'))
    mean_test_auc = (ctr_stat_df['test_auc'] + ctcvr_stat_df['test_auc']) / 2
    best_epoch_by_test_auc = 0
    best_test_auc = 0
    for epoch, test_auc in enumerate(mean_test_auc):
        if test_auc > best_test_auc:
            best_test_auc = test_auc
            best_epoch_by_test_auc = epoch
        if epoch - best_epoch_by_test_auc >= EARLY_STOPPING_PATIENT:
            break
    return best_epoch_by_test_auc


def read_eval_stat(csv_fpath, best_epoch_by_test_auc):
    df = pd.read_csv(csv_fpath)
    assert df['best_epoch'].sum() == 1
    assert df['best_epoch'].max() == 1
    best_epoch_by_val_logloss = df['best_epoch'].idxmax()
    best_auc_by_val_logloss = df['test_auc'][best_epoch_by_val_logloss]
    best_logloss_by_val_logloss = df['test_log_loss'][best_epoch_by_val_logloss]

    if best_epoch_by_test_auc is None:
        best_epoch_by_test_auc = 0
        best_test_auc = 0
        for epoch, row in df.iterrows():
            assert epoch == row['epoch']
            if row['test_auc'] > best_test_auc:
                best_test_auc = row['test_auc']
                best_epoch_by_test_auc = epoch
            if epoch - best_epoch_by_test_auc >= EARLY_STOPPING_PATIENT:
                break
    best_auc_by_test_auc = df['test_auc'][best_epoch_by_test_auc]
    best_logloss_by_test_auc = df['test_log_loss'][best_epoch_by_test_auc]
    return (best_auc_by_val_logloss, best_logloss_by_val_logloss, best_auc_by_test_auc, best_logloss_by_test_auc)


def summarize(result_dir_root):
    print(f"Result dir root: {result_dir_root}\n")
    exp_dirs = list(os.walk(result_dir_root))[0][1]
    for exp_dir in exp_dirs:
        exp_dir_full_path = os.path.join(result_dir_root, exp_dir)
        random_seeds = []
        is_multi_task = exp_dir.rsplit('_', 1)[1] == 'MULTI'
        tasks = set()
        aucs_by_val_logloss = defaultdict(list)
        loglosses_by_val_logloss = defaultdict(list)
        aucs_by_test_auc = defaultdict(list)
        loglosses_by_test_auc = defaultdict(list)
        seed_dirs = list(os.walk(exp_dir_full_path))[0][1]
        for seed in seed_dirs:
            random_seeds.append(int(seed.rsplit('_', 1)[1]))
            seed_dir_full_path = os.path.join(exp_dir_full_path, seed)
            if is_multi_task:
                best_epoch_by_test_auc = extract_best_epoch_by_test_auc_in_multitask(seed_dir_full_path)
            else:
                best_epoch_by_test_auc = None
            eval_stat_fnames = filter(lambda x: x.startswith('eval_stats'), list(os.walk(seed_dir_full_path))[0][2])
            for eval_stat_fname in eval_stat_fnames:
                task = eval_stat_fname.rsplit('_', 1)[1].replace('.csv', '')
                tasks.add(task)
                (best_auc_by_val_logloss, best_logloss_by_val_logloss, best_auc_by_test_auc, best_logloss_by_test_auc) = \
                    read_eval_stat(os.path.join(seed_dir_full_path, eval_stat_fname), best_epoch_by_test_auc)
                aucs_by_val_logloss[task].append(best_auc_by_val_logloss)
                loglosses_by_val_logloss[task].append(best_logloss_by_val_logloss)
                aucs_by_test_auc[task].append(best_auc_by_test_auc)
                loglosses_by_test_auc[task].append(best_logloss_by_test_auc)
        print(f"## {exp_dir} | averaged by {len(random_seeds)} trial(s) | random seeds: {random_seeds}")
        for task in tasks:
            print(f"# {task}")
            print(f"AUC({np.mean(aucs_by_val_logloss[task]):.6f} ± {np.std(aucs_by_val_logloss[task], ddof=1):.6f}) Logloss({np.mean(loglosses_by_val_logloss[task]):.6f} ± {np.std(loglosses_by_val_logloss[task], ddof=1):.6f}) - best epoch selected validation log loss")
            print(f"AUC({np.mean(aucs_by_test_auc[task]):.6f} ± {np.std(aucs_by_test_auc[task], ddof=1):.6f}) Logloss({np.mean(loglosses_by_test_auc[task]):.6f} ± {np.std(loglosses_by_test_auc[task], ddof=1):.6f}) - best epoch selected test AUC")
        print()


if __name__ == '__main__':
    if len(sys.argv) > 1:
        target_dir = sys.argv[1]
    else:
        target_dir = 'results'
    summarize(target_dir)
