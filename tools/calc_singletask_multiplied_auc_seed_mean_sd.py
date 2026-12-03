import numpy as np
import pandas as pd
from metric import auc

TRAINING_RANDOM_SEEDS = [42, 43, 44, 45, 46]


def run():
    df = pd.read_csv('data/AliExpress_US/test.csv')
    aucs = []
    for seed in TRAINING_RANDOM_SEEDS:
        with open(f'results/singletask_mlp_CTR/seed_{seed}/search_id_list_test.npy', 'rb') as fin:
            search_ids_for_ctr = np.load(fin)
        with open(f'results/singletask_mlp_CVR/seed_{seed}/search_id_list_test.npy', 'rb') as fin:
            search_ids_for_cvr = np.load(fin)
        assert all(search_ids_for_ctr == search_ids_for_cvr)
        assert all(search_ids_for_ctr == df['search_id'])

        with open(f'results/singletask_mlp_CTR/seed_{seed}/best_test_CTR_pred.npy', 'rb') as fin:
            ctr_pred = np.load(fin)
        with open(f'results/singletask_mlp_CVR/seed_{seed}/best_test_CVR_pred.npy', 'rb') as fin:
            cvr_pred = np.load(fin)
        assert len(ctr_pred) == len(cvr_pred)
        ctcvr_pred = ctr_pred * cvr_pred
        aucs.append(auc(df['conversion'], ctcvr_pred))
    print(f"seeds({len(TRAINING_RANDOM_SEEDS)}): {TRAINING_RANDOM_SEEDS}")
    print(f"AUC mean: {np.mean(aucs):.6f}")
    print(f"AUC SD: {np.std(aucs, ddof=1):.6f}")


if __name__ == '__main__':
    run()
