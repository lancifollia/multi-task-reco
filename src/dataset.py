import os
import pandas as pd
import torch
from loguru import logger


class AliExpressDataset(torch.utils.data.Dataset):
    def __init__(self,
                 dataset_path,
                 filterin_search_id_path=None,
                 filterout_search_id_path=None,
             ):
        self._dataset = pd.read_csv(dataset_path)

        if filterin_search_id_path:
            with open(str(filterin_search_id_path), 'r') as fin:
                target_search_ids = list(map(int, fin.readlines()))
            self._dataset = self._dataset[self._dataset['search_id'].isin(target_search_ids)]
        if filterout_search_id_path:
            with open(str(filterout_search_id_path), 'r') as fin:
                target_search_ids = list(map(int, fin.readlines()))
            self._dataset = self._dataset[~self._dataset['search_id'].isin(target_search_ids)]

        logger.info(f"dataset loaded. size: {self._dataset.shape[0]:,}")

    def __len__(self):
        return self._dataset.shape[0]

    def __getitem__(self):
        pass
