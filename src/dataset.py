import numpy as np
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

        self._initialize_assets()

        categorical_column_max_values = [v[1] for v in self.categorical_column_max_values]
        start_offsets = np.cumsum(np.array(categorical_column_max_values[:-1])+1)
        start_offsets = np.insert(start_offsets, 0, 0)
        categorical_columns = [_c for _c in self._dataset.columns
            if _c.startswith('categorical') and _c not in self.constant_categorical_columns]
        assert categorical_columns == [v[0] for v in self.categorical_column_max_values]
        assert np.all(self._dataset[categorical_columns].min().to_numpy() >= np.array([0] * len(categorical_columns)))
        assert self._dataset[categorical_columns].max().to_list() == categorical_column_max_values
        self.categorical_features = (self._dataset[categorical_columns] + start_offsets).to_numpy()
        logger.info(f"categorical features: {categorical_columns}")
        self.num_categorical_embeddings = start_offsets[-1] + categorical_column_max_values[-1] + 1
        logger.info(f"number of categorical embeddings: {self.num_categorical_embeddings:,}")

        numerical_columns = [_c for _c in self._dataset.columns
            if _c.startswith('numerical') and _c not in self.constant_numerical_columns]
        self.numerical_features = (self._dataset[numerical_columns]).to_numpy()
        logger.info(f"numerical features: {numerical_columns}")

        self.click_labels = self._dataset['click'].to_numpy()
        self.conv_labels = self._dataset['conversion'].to_numpy()

    def __len__(self):
        return self._dataset.shape[0]

    def __getitem__(self, index):
        return self.categorical_features[index], self.numerical_features[index], self.click_labels[index], self.conv_labels[index]

    def _initialize_assets(self):
        self.constant_numerical_columns = {'numerical_58', 'numerical_59', 'numerical_60'}
        self.constant_categorical_columns = {'categorical_1'}
        self.categorical_column_max_values = [('categorical_2', 3),
                                             ('categorical_3', 6),
                                             ('categorical_4', 1),
                                             ('categorical_5', 20),
                                             ('categorical_6', 6),
                                             ('categorical_7', 49),
                                             ('categorical_8', 7),
                                             ('categorical_9', 7),
                                             ('categorical_10', 1),
                                             ('categorical_11', 1),
                                             ('categorical_12', 1),
                                             ('categorical_13', 1),
                                             ('categorical_14', 1),
                                             ('categorical_15', 1),
                                             ('categorical_16', 1)]
