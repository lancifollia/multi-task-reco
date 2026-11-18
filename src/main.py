import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, BatchSampler, RandomSampler, SequentialSampler
from loguru import logger

from dataset import AliExpressDataset


def set_random_seed(random_seed: int) -> None:
    logger.info(f"Set random seed: {random_seed}")
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)


def main(dataset_name,
         dataset_path,
         validation_search_id_list_path,
         model_name,
         epoch,
         learning_rate,
         batch_size,
         embed_dim,
         device,
         save_dir
     ):
    device = torch.cuda.device(device)

    # Load datasets
    logger.info('loading training data')
    train_data = AliExpressDataset(os.path.join(dataset_path, dataset_name, 'train.csv'),
                                   exclude_search_ids_path=validation_search_id_list_path)
    logger.info('loading validation data')
    val_data = AliExpressDataset(os.path.join(dataset_path, dataset_name, 'train.csv'),
                                 include_search_ids_path=validation_search_id_list_path)
    logger.info('loading test data')
    test_data = AliExpressDataset(os.path.join(dataset_path, dataset_name, 'test.csv'))

    set_random_seed(42)
    
    # Set dataloaders
    train_sampler = BatchSampler(RandomSampler(train_data),
                                 batch_size=batch_size,
                                 drop_last=False)
    train_dataloader = DataLoader(train_data,
                                  sampler=train_sampler,
                                  batch_size=None,
                                  num_workers=4)
    val_sampler = BatchSampler(SequentialSampler(val_data),
                               batch_size=batch_size,
                               drop_last=False)
    val_dataloader = DataLoader(val_data,
                                sampler=val_sampler,
                                batch_size=None,
                                num_workers=4)
    test_sampler = BatchSampler(SequentialSampler(test_data),
                                batch_size=batch_size,
                                drop_last=False)
    test_dataloader = DataLoader(test_data,
                                 sampler=test_sampler,
                                 batch_size=None,
                                 num_workers=4)

    # Get model

    # Set criterion

    # Train

    # Test
    
    logger.info('Done')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', default='AliExpress_US', choices=['AliExpress_US'])
    parser.add_argument('--dataset_path', default='./data/')
    parser.add_argument('--validation_search_id_list_path', default='./data/splits/us_validation_search_ids.txt')
    parser.add_argument('--model_name', choices=['singletask'])
    parser.add_argument('--epoch', type=int, default=50)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--save_dir', default='chkpt')
    args = parser.parse_args()
    main(args.dataset_name,
         args.dataset_path,
         args.validation_search_id_list_path,
         args.model_name,
         args.epoch,
         args.learning_rate,
         args.batch_size,
         args.embed_dim,
         args.device,
         args.save_dir)
