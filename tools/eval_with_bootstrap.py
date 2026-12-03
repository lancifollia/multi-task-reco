import numpy as np
import pandas as pd

from tqdm import tqdm

from metric import auc

TRAINING_RANDOM_SEEDS = [42, 43, 44, 45, 46]


def load_averaged_pred(model_name, task, ref_search_id_list):
    preds = []
    for seed in TRAINING_RANDOM_SEEDS:
        with open(f'results/{model_name}/seed_{seed}/search_id_list_test.npy', 'rb') as fin:
            search_id_list = np.load(fin)
            assert all(search_id_list == ref_search_id_list)
        with open(f'results/{model_name}/seed_{seed}/best_test_{task}_pred.npy', 'rb') as fin:
            preds.append(np.load(fin))
    preds = np.stack(preds)
    print(f"load model(average {len(TRAINING_RANDOM_SEEDS)} seed predictions): {model_name} (average prediction score SD: {preds.std(axis=0).mean():.6f})")
    return preds.mean(axis=0)


def run(task, base_model_name, target_model_names, n_repeat):
    print(f"task: {task}")
    print(f"base model: {base_model_name}")
    print(f"target models: {target_model_names}")
    print(f"n_repeat: {n_repeat:,}")
    
    np.random.seed(42)

    df = pd.read_csv('data/AliExpress_US/test.csv', usecols=['search_id', 'click', 'conversion'])

    unique_search_ids = df['search_id'].unique()
    print(f"Number of unique search IDs: {len(unique_search_ids):,}")

    df.insert(len(df.columns), base_model_name, load_averaged_pred(base_model_name, task, df['search_id']))
    for model_name in target_model_names:
        df.insert(len(df.columns), model_name, load_averaged_pred(model_name, task, df['search_id']))
    print(f"{'=' * 10}")

    if task == 'CVR':
        num_total_events = df.shape[0]
        df = df[df['click'] == 1]
        print(f"use clicked events only. data reduced {num_total_events:,} -> {df.shape[0]:,}")
    target_col = 'click' if task == 'CTR' else 'conversion'

    eval_stats = {model_name: [] for model_name in target_model_names}
    search_id_shrinkages = []
    for _ in tqdm(range(n_repeat)):
        sampled_search_ids = np.random.choice(unique_search_ids, size=len(unique_search_ids), replace=True)
        counted_sampled_search_ids = np.unique_counts(sampled_search_ids)
        sampled_search_ids_df = pd.DataFrame({
            'search_id': counted_sampled_search_ids.values,
            'weight': counted_sampled_search_ids.counts})
        label_df = pd.merge(df, sampled_search_ids_df, on='search_id', how='inner')
        search_id_shrinkages.append(1 - len(label_df['search_id'].unique()) / len(df['search_id'].unique()))
        base_auc = auc(label_df[target_col], label_df[base_model_name], label_df['weight'])
        for model_name in target_model_names:
            target_auc = auc(label_df[target_col], label_df[model_name], label_df['weight'])
            eval_stats[model_name].append(target_auc - base_auc)

    print(f"\naverage fraction of search_ids left out: {np.mean(search_id_shrinkages):.6f}\n")
    for model_name in target_model_names:
        print(f"{model_name} - {base_model_name}")
        print(f"  -  2.5th: {np.quantile(eval_stats[model_name], 0.025):.6f}")
        print(f"  - 97.5th: {np.quantile(eval_stats[model_name], 0.975):.6f}")
        print()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['CTR', 'CVR', 'CTCVR'])
    parser.add_argument('--base_model_name')
    parser.add_argument('--target_model_names')
    parser.add_argument('--n_repeat', type=int, default=1000)

    args = parser.parse_args()
    run(args.task,
        args.base_model_name,
        args.target_model_names.split(','),
        args.n_repeat
        )
