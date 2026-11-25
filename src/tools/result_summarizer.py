import os
import sys
from collections import defaultdict

import pandas as pd
import numpy as np


def read_eval_stat(csv_fpath):
    df = pd.read_csv(csv_fpath)
    best_epoch = df['val_log_loss'].idxmin()
    best_epoch_auc = df['test_auc'][best_epoch]
    best_epoch_logloss = df['test_log_loss'][best_epoch]
    best_test_auc = df['test_auc'].max()
    best_test_logloss = df['test_log_loss'].min()
    return (best_epoch_auc, best_epoch_logloss, best_test_auc, best_test_logloss)

def summarize(result_dir_root):
    print(f"Result dir root: {result_dir_root}\n")
    exp_dirs = list(os.walk(result_dir_root))[0][1]
    for exp_dir in exp_dirs:
        exp_dir_full_path = os.path.join(result_dir_root, exp_dir)
        random_seeds = []
        tasks = set()
        best_epoch_aucs = defaultdict(list)
        best_epoch_loglosses = defaultdict(list)
        best_test_aucs = defaultdict(list)
        best_test_loglosses = defaultdict(list)
        seed_dirs = list(os.walk(exp_dir_full_path))[0][1]
        for seed in seed_dirs:
            random_seeds.append(int(seed.rsplit('_', 1)[1]))
            seed_dir_full_path = os.path.join(exp_dir_full_path, seed)
            eval_stat_fnames = filter(lambda x: x.startswith('eval_stats'), list(os.walk(seed_dir_full_path))[0][2])
            for eval_stat_fname in eval_stat_fnames:
                task = eval_stat_fname.rsplit('_', 1)[1].replace('.csv', '')
                tasks.add(task)
                (best_epoch_auc, best_epoch_logloss, best_test_auc, best_test_logloss) = \
                    read_eval_stat(os.path.join(seed_dir_full_path, eval_stat_fname))
                best_epoch_aucs[task].append(best_epoch_auc)
                best_epoch_loglosses[task].append(best_epoch_logloss)
                best_test_aucs[task].append(best_test_auc)
                best_test_loglosses[task].append(best_test_logloss)
        print(f"# {exp_dir} | averaged by {len(random_seeds)} trial(s) | random seeds: {random_seeds}")
        for task in tasks:
            print(f"- {task}")
            print(f"At best epoch: AUC({np.mean(best_epoch_aucs[task]):.5f}) Logloss({np.mean(best_epoch_loglosses[task]):.5f})")
            print(f"best value: AUC({np.mean(best_test_aucs[task]):.5f}) Logloss({np.mean(best_test_loglosses[task]):.5f})")
        print()


if __name__ == '__main__':
    summarize(sys.argv[1])
