import numpy as np
import pandas as pd
import torch
from loguru import logger


class AliExpressDataset(torch.utils.data.Dataset):
    def __init__(self,
                 dataset_path,
                 include_search_ids_path=None,
                 exclude_search_ids_path=None,
                 remove_unclicked_events=False
             ):
        df = pd.read_csv(dataset_path)

        if include_search_ids_path:
            with open(str(include_search_ids_path), 'r') as fin:
                target_search_ids = list(map(int, fin.readlines()))
            df = df[df['search_id'].isin(target_search_ids)]
        if exclude_search_ids_path:
            with open(str(exclude_search_ids_path), 'r') as fin:
                target_search_ids = list(map(int, fin.readlines()))
            df = df[~df['search_id'].isin(target_search_ids)]

        if remove_unclicked_events:
            df = df[df['click'] == 1]

        logger.info(f"dataset loaded. size: {df.shape[0]:,}")

        self._initialize_assets()

        categorical_column_max_values = [v[1] for v in self.categorical_column_max_values]
        start_offsets = np.cumsum(np.array(categorical_column_max_values[:-1])+1)
        start_offsets = np.insert(start_offsets, 0, 0)
        categorical_columns = [_c for _c in df.columns
            if _c.startswith('categorical') and _c not in self.constant_categorical_columns]
        assert categorical_columns == [v[0] for v in self.categorical_column_max_values]
        assert np.all(df[categorical_columns].min().to_numpy() >= np.array([0] * len(categorical_columns)))
        assert np.all(df[categorical_columns].max().to_numpy() <= np.array(categorical_column_max_values))
        self.categorical_features = (df[categorical_columns] + start_offsets).to_numpy()
        self.num_categorical_features = len(categorical_columns)
        logger.info(f"categorical features({self.num_categorical_features}): {categorical_columns}")

        self.num_categorical_embeddings = start_offsets[-1] + categorical_column_max_values[-1] + 1
        logger.info(f"number of categorical embeddings: {self.num_categorical_embeddings:,}")

        numerical_columns = [_c for _c in df.columns
            if _c.startswith('numerical') and _c not in self.constant_numerical_columns]
        self.numerical_features = (df[numerical_columns]).to_numpy(dtype=np.float32)
        self.num_numerical_features = len(numerical_columns)
        logger.info(f"numerical features({self.num_numerical_features}): {numerical_columns}")

        self.search_ids = df['search_id'].to_numpy()

        self.click_labels = df['click'].to_numpy(dtype=np.float32)
        self.conv_labels = df['conversion'].to_numpy(dtype=np.float32)

        del df

    def __len__(self):
        return len(self.click_labels)

    def __getitem__(self, index):
        return self.categorical_features[index], self.numerical_features[index], self.click_labels[index], self.conv_labels[index]

    def _initialize_assets(self):
        # The following characteristics are only valid in the AliExpress_US dataset.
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

    def get_num_categorical_feats(self):
        return self.num_categorical_features

    def get_num_numerical_feats(self):
        return self.num_numerical_features

    def get_num_categorical_embeddings(self):
        return self.num_categorical_embeddings

    def get_search_ids(self):
        return self.search_ids
