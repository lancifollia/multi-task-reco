import os
import numpy as np

TRAINING_RANDOM_SEEDS = [42, 43, 44, 45, 46]


def run():
    for seed in TRAINING_RANDOM_SEEDS:
        target_dir_path = f'results/singletask_mlp_multiplied_CTCVR/seed_{seed}/'
        if not os.path.exists(target_dir_path):
            os.makedirs(target_dir_path)

        with open(f'results/singletask_mlp_CTR/seed_{seed}/search_id_list_test.npy', 'rb') as fin:
            search_ids_for_ctr = np.load(fin)
        with open(f'results/singletask_mlp_CVR/seed_{seed}/search_id_list_test.npy', 'rb') as fin:
            search_ids_for_cvr = np.load(fin)
        assert all(search_ids_for_ctr == search_ids_for_cvr)
        fpath = target_dir_path + 'search_id_list_test.npy'
        with open(fpath, 'wb') as fout:
            np.save(fout, search_ids_for_ctr)
        print(fpath)

        with open(f'results/singletask_mlp_CTR/seed_{seed}/best_test_CTR_pred.npy', 'rb') as fin:
            ctr_pred = np.load(fin)
        with open(f'results/singletask_mlp_CVR/seed_{seed}/best_test_CVR_pred.npy', 'rb') as fin:
            cvr_pred = np.load(fin)
        assert len(ctr_pred) == len(cvr_pred)
        ctcvr_pred = ctr_pred * cvr_pred
        fpath = target_dir_path + 'best_test_CTCVR_pred.npy'
        with open(fpath, 'wb') as fout:
            np.save(fout, ctcvr_pred)
        print(fpath)

    print('Done')


if __name__ == '__main__':
    run()
