import json
import random

import numpy as np
import pandas as pd
import torch
from loguru import logger

from calibration import train_platt, pred_platt
from metric import ece, pcoc


TRAINING_SEEDS = [42, 43, 44, 45, 46]
TASK_TO_TASK_TYPE = {
    'CTR': 'click',
    'CVR-clicked': 'clicked_conversion',
    'CTCVR': 'conversion'
}


def set_random_seed(random_seed: int) -> None:
    logger.info(f"Set random seed: {random_seed}")
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)


def load_labels_and_search_ids(data_type):
    assert data_type in ['val', 'test']
    if data_type == 'val':
        val_search_ids = set()
        with open('data/splits/us_validation_search_ids.txt', 'rb') as fin:
            val_search_ids = set(map(int, fin.readlines()))
        df = pd.read_csv('data/AliExpress_US/train.csv',
                         usecols=['search_id', 'click', 'conversion'])
        df = df[df['search_id'].isin(val_search_ids)]
    else:
        df = pd.read_csv('data/AliExpress_US/test.csv',
                         usecols=['search_id', 'click', 'conversion'])
    labels = {
        'click': df['click'].to_numpy(dtype=np.float64),
        'conversion': df['conversion'].to_numpy(dtype=np.float64),
        'clicked_conversion': df[df['click'] == 1]['conversion'].to_numpy(dtype=np.float64)
    }
    return df['search_id'], labels


def load_preds(model_dir, task, data_type, search_ids):
    if search_ids is not None:
        with open(model_dir + f"search_id_list_{data_type}.npy", 'rb') as fin:
            assert all(search_ids == np.load(fin))
    with open(model_dir + f"best_{data_type}_{task}_pred.npy", 'rb') as fin:
        return np.load(fin)


def dump_np_array(array, fpath, dtype):
    with open(fpath, 'wb') as fout:
        np.save(fout, np.array(array).astype(dtype))


def dump_trained_params(model_dir, task, model_name, model):
    if model_name == 'platt':
        with open(model_dir + f'cali_model_param_{task}_{model_name}.json', 'w') as fout:
            param = {'alpha': float(model.alpha.detach().cpu()),
                     'beta': float(model.beta.detach().cpu())}
            json.dump(param, fout)
        return model
    else:
        raise ValueError(f"Invalid calibration model name: {model_name}")


def train_calibration_model(labels, preds, model_name, device):
    if model_name == 'platt':
        model = train_platt(labels, preds, device)
        return model
    else:
        raise ValueError(f"Invalid calibration model name: {model_name}")


def calc_calibrated_preds(inputs, model, model_name, device):
    if model_name == 'platt':
        preds = pred_platt(inputs, model, device)
        return preds
    else:
        raise ValueError(f"Invalid calibration model name: {model_name}")


def run(task, model_name, cali_model_name, device):
    val_search_ids, val_labels = load_labels_and_search_ids('val')
    logger.info("validation data loaded")
    test_search_ids, test_labels = load_labels_and_search_ids('test')
    logger.info("test data loaded")

    task_type = TASK_TO_TASK_TYPE[task]
    for seed in TRAINING_SEEDS:
        logger.info(f"### seed({seed}) task({task}) model({model_name}) cali_model({cali_model_name})")
        model_dir = f'results/{model_name}/seed_{seed}/'
        val_preds = load_preds(model_dir, task, 'val', val_search_ids)
        cali_model = train_calibration_model(val_labels[task_type],
                                             val_preds,
                                             cali_model_name,
                                             device)
        test_preds = load_preds(model_dir, task, 'test', test_search_ids)
        cali_preds_on_test_set = calc_calibrated_preds(test_preds,
                                                       cali_model,
                                                       cali_model_name,
                                                       device)
        dump_trained_params(model_dir, task, cali_model_name, cali_model)
        assert len(test_preds) == len(cali_preds_on_test_set)
        ece_raw = ece(test_labels[task_type], test_preds)
        pcoc_raw = pcoc(test_labels[task_type], test_preds)
        ece_cali = ece(test_labels[task_type], cali_preds_on_test_set)
        pcoc_cali = pcoc(test_labels[task_type], cali_preds_on_test_set)
        logger.info(f"ECE: {ece_raw:.6f} -> {ece_cali:.6f} (after calibration)")
        logger.info(f"PCOC: {pcoc_raw:.6f} -> {pcoc_cali:.6f} (after calibration)")
        cali_preds_fpath = model_dir + f"calibrated_test_{task}_pred.npy"
        dump_np_array(cali_preds_on_test_set,
                      cali_preds_fpath,
                      np.float32)
        logger.info(f"dumped: {cali_preds_fpath}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['CTR', 'CVR', 'CVR-clicked', 'CTCVR'])
    parser.add_argument('--model_name')
    parser.add_argument('--cali_model_name', choices=['platt'])
    parser.add_argument('--device', default='cuda:0')

    args = parser.parse_args()
    run(args.task,
        args.model_name,
        args.cali_model_name,
        args.device)
