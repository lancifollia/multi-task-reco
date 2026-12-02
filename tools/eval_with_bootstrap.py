import numpy as np
import pandas as pd

from tqdm import tqdm

from metric import auc

TRAINING_RANDOM_SEEDS = [42, 43, 44, 45, 46]


def load_averaged_pred(model_name, task):
    pred = None
    for seed in TRAINING_RANDOM_SEEDS:
        fpath = f'results/{model_name}/seed_{seed}/best_test_{task}_pred.npy'
        p = np.load(open(fpath, 'rb'))
        if pred is None:
            pred = p
        else:
            pred += p
    return pred / len(TRAINING_RANDOM_SEEDS)


def run(task, base_model_name, target_model_names, n_repeat):
    print(f"task: {task}")
    print(f"base model: {base_model_name}")
    print(f"target models: {target_model_names}")
    print(f"n_repeat: {n_repeat:,}")
    
    np.random.seed(42)

    df = pd.read_csv('data/AliExpress_US/test.csv', usecols=['search_id', 'click', 'conversion'])

    unique_search_ids = df['search_id'].unique()
    print(f"Number of unique search IDs: {len(unique_search_ids):,}")
    print(f"{'=' * 10}")

    base_pred = load_averaged_pred(base_model_name, task)
    target_preds = {model_name: load_averaged_pred(model_name, task)
                    for model_name in target_model_names}
    eval_stats = {model_name: [] for model_name in target_model_names}
    for _ in tqdm(range(n_repeat)):
        sampled_search_ids = np.random.choice(unique_search_ids, size=len(unique_search_ids), replace=True)
        counted_sampled_search_ids = np.unique_counts(sampled_search_ids)
        sampled_search_ids_df = pd.DataFrame({
            'search_id': counted_sampled_search_ids.values,
            'weight': counted_sampled_search_ids.counts})
        label_df = pd.merge(df, sampled_search_ids_df, on='search_id', how='outer')
        if task in ['CTR', 'CTCVR']:
            sampled_rows_indices = label_df.index[label_df['weight'].notna()]
            task_key = 'click' if task == 'CTR' else 'CTCVR'
            sampled_labels = label_df[task_key][sampled_rows_indices]
        elif task == 'CVR':
            sampled_rows_indices = label_df.index[label_df['weight'].notna() & label_df['click'] == 1]
            sampled_labels = label_df['conversion'][sampled_rows_indices]
        else:
            raise ValueError(f"Invalid task: {task}")
        sample_weights = label_df['weight'][sampled_rows_indices]
        sampled_base_pred = base_pred[sampled_rows_indices]
        base_auc = auc(sampled_labels, sampled_base_pred, sample_weights)
        for model_name in target_model_names:
            sampled_target_pred = target_preds[model_name][sampled_rows_indices]
            target_auc = auc(sampled_labels, sampled_target_pred, sample_weights)
            eval_stats[model_name].append(target_auc - base_auc)

    print()
    for model_name in target_model_names:
        print(model_name)
        print(f"  -  2.5th: {np.quantile(eval_stats[model_name], 0.025):.6f}")
        print(f"  - 97.5th: {np.quantile(eval_stats[model_name], 0.975):.6f}")
        print()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['CTR', 'CVR', 'CVCTR'])
    parser.add_argument('--base_model_name')
    parser.add_argument('--target_model_names')
    parser.add_argument('--n_repeat', type=int, default=1000)

    args = parser.parse_args()
    run(args.task,
        args.base_model_name,
        args.target_model_names.split(','),
        args.n_repeat
        )
