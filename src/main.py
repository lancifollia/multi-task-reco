from posix import remove
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, BatchSampler, RandomSampler, SequentialSampler
from loguru import logger

from dataset import AliExpressDataset
from functions import train, validate
from models import get_model


def set_random_seed(random_seed: int) -> None:
    logger.info(f"Set random seed: {random_seed}")
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)


def dump_stats_into_csv(model_name, task, losses, val_stats, test_stats):
    import datetime
    now = datetime.datetime.now()
    dir_name = 'eval_stats'
    if not os.path.exists(dir_name):
        os.makedirs(dir_name)
    fpath = f'{dir_name}/{now:%Y%m%d_%H%M}__{model_name}__{task}.csv'
    with open(fpath, 'w') as fout:
        fout.write("epoch,train_loss,val_loss,test_loss,val_auc,val_log_loss,val_ece,val_pcoc,test_auc,test_log_loss,test_ece,test_pcoc\n")
        for epoch in range(len(losses)):
            line = [f"{epoch}"]
            loss = losses[epoch]
            line.extend([f"{loss['train']:.5f}", f"{loss['val']:.5f}", f"{loss['test']:.5f}"])
            val_stat = val_stats[epoch]
            line.extend([f"{val_stat['auc']:.5f}", f"{val_stat['log_loss']:.5f}", f"{val_stat['ece']:.5f}", f"{val_stat['pcoc']:.5f}"])
            test_stat = test_stats[epoch]
            line.extend([f"{test_stat['auc']:.5f}", f"{test_stat['log_loss']:.5f}", f"{test_stat['ece']:.5f}", f"{test_stat['pcoc']:.5f}"])
            fout.write(','.join(line) + '\n')
    logger.info(f"Evaluation stat dumped to: {fpath}")


def verify_dataloader(dataloader):
    for cate_ids, nume_feats, clicks, convs in dataloader:
        assert cate_ids.dtype == torch.int64
        assert torch.all(cate_ids >= 0)
        assert torch.all(cate_ids < 121)

        assert nume_feats.dtype == torch.float32

        assert clicks.dtype == torch.float32
        assert torch.all(clicks <= 1.0)
        assert torch.all(clicks >= 0.0)

        assert convs.dtype == torch.float32
        assert torch.all(convs <= 1.0)
        assert torch.all(convs >= 0.0)
        break

def main(dataset_name,
         dataset_path,
         validation_search_id_list_path,
         model_name,
         task,
         epoch,
         learning_rate,
         batch_size,
         embed_dim,
         device,
         debug
     ):
    logger.info('loading training data')
    remove_unclicked_events = (task == 'CVR')
    logger.info(f'task: {task}, remove unclicked events: {remove_unclicked_events}')
    train_data = AliExpressDataset(os.path.join(dataset_path, dataset_name, 'train.csv'),
                                   exclude_search_ids_path=validation_search_id_list_path,
                                   remove_unclicked_events=remove_unclicked_events)
    logger.info('loading validation data')
    val_data = AliExpressDataset(os.path.join(dataset_path, dataset_name, 'train.csv'),
                                 include_search_ids_path=validation_search_id_list_path,
                                 remove_unclicked_events=remove_unclicked_events)
    logger.info('loading test data')
    test_data = AliExpressDataset(os.path.join(dataset_path, dataset_name, 'test.csv'),
                                  remove_unclicked_events=remove_unclicked_events)

    set_random_seed(42)
    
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
    if debug:
        verify_dataloader(train_dataloader)
        verify_dataloader(val_dataloader)
        verify_dataloader(test_dataloader)

    model = get_model(model_name,
                      num_cate_feats=train_data.get_num_categorical_feats(),
                      num_cate_embeds=train_data.get_num_categorical_embeddings(),
                      num_nume_feats=train_data.get_num_numerical_feats(),
                      embed_dim=embed_dim).to(device)
    
    criterion = torch.nn.BCELoss().to(device)

    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=learning_rate,
                                 weight_decay=1e-6)

    losses = []
    val_stats = []
    test_stats = []
    for _epoch in range(epoch):
        train_loss = train(train_dataloader,
                           model,
                           criterion,
                           optimizer,
                           _epoch,
                           device,
                           task)
        val_stat, val_loss = validate(val_dataloader,
                                      'val',
                                      model,
                                      criterion,
                                      _epoch,
                                      device,
                                      task)
        test_stat, test_loss = validate(test_dataloader,
                                        'test',
                                        model,
                                        criterion,
                                        _epoch,
                                        device,
                                        task)
        logger.info(f"Epoch {_epoch} loss: train({train_loss:.5f}) val({val_loss:.5f}) test({test_loss:.5f})")
        logger.info(f"Epoch {_epoch} Valdation AUC({val_stat['auc']:.5f}) LogLoss({val_stat['log_loss']:.5f}) ECE({val_stat['ece']:.5f}) PCOC({val_stat['pcoc']:.5f})")
        logger.info(f"Epoch {_epoch} Test AUC({test_stat['auc']:.5f}) LogLoss({test_stat['log_loss']:.5f}) ECE({test_stat['ece']:.5f}) PCOC({test_stat['pcoc']:.5f})")

        losses.append({'train': train_loss, 'val': val_loss, 'test': test_loss})
        val_stats.append(val_stat)
        test_stats.append(test_stat)
    
    dump_stats_into_csv(model_name, task, losses, val_stats, test_stats)
    logger.info('Done')


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', default='AliExpress_US', choices=['AliExpress_US'])
    parser.add_argument('--dataset_path', default='./data/')
    parser.add_argument('--validation_search_id_list_path', default='./data/splits/us_validation_search_ids.txt')
    parser.add_argument('--model_name', choices=['singletask_mlp'])
    parser.add_argument('--task', choices=['CTR', 'CTCVR', 'CVR'])
    parser.add_argument('--epoch', type=int, default=50)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--debug', default=False)
    args = parser.parse_args()
    main(args.dataset_name,
         args.dataset_path,
         args.validation_search_id_list_path,
         args.model_name,
         args.task,
         args.epoch,
         args.learning_rate,
         args.batch_size,
         args.embed_dim,
         args.device,
         args.debug)
