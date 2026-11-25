import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, BatchSampler, RandomSampler, SequentialSampler
from loguru import logger

from dataset import AliExpressDataset
from functions import train, evaluate
from models import get_model


def set_random_seed(random_seed: int) -> None:
    logger.info(f"Set random seed: {random_seed}")
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)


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


def dump_np_array(array, fpath, dtype):
    with open(fpath, 'wb') as fout:
        np.save(fout, np.array(array).astype(dtype))


def get_target_eval_tasks(task):
    if task == 'CTR':
        return ['CTR']
    elif task == 'CVR':
        return ['CVR', 'CVR-clicked']
    elif task == 'CTCVR':
        return ['CTCVR']
    elif task == 'MULTI':
        return ['CTR', 'CTCVR']
    else:
        raise ValueError(f"Invalid task: {task}")


def main(dataset_name,
         dataset_path,
         validation_search_id_list_path,
         model_name,
         task,
         target_epoch,
         learning_rate,
         batch_size,
         embed_dim,
         random_seed,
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
                                 remove_unclicked_events=False)
    logger.info('loading test data')
    test_data = AliExpressDataset(os.path.join(dataset_path, dataset_name, 'test.csv'),
                                  remove_unclicked_events=False)

    set_random_seed(random_seed)
    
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

    best_epoch = 0
    is_best_epoch_freezed = False
    early_stopping_patience = 2
    best_val_loss = 1000
    best_val_pred, best_test_pred = [], []

    for epoch in range(target_epoch):
        train_loss = train(train_dataloader,
                           model,
                           criterion,
                           optimizer,
                           epoch,
                           device,
                           task)
        val_stat, val_loss, val_pred = evaluate(val_dataloader,
                                                'val',
                                                model,
                                                criterion,
                                                epoch,
                                                device,
                                                task)
        test_stat, test_loss, test_pred = evaluate(test_dataloader,
                                                   'test',
                                                   model,
                                                   criterion,
                                                   epoch,
                                                   device,
                                                   task)
        logger.info(f"epoch {epoch} loss: train({train_loss:.5f}) val({val_loss:.5f}) test({test_loss:.5f})")
        for target_eval_task in get_target_eval_tasks(task):
            _val_stat = val_stat[target_eval_task]
            _test_stat = test_stat[target_eval_task]
            logger.info(f"task {target_eval_task}: valdation AUC({_val_stat['auc']:.5f}) LogLoss({_val_stat['log_loss']:.5f}) ECE({_val_stat['ece']:.5f}) PCOC({_val_stat['pcoc']:.5f})")
            logger.info(f"task {target_eval_task}: test AUC({_test_stat['auc']:.5f}) LogLoss({_test_stat['log_loss']:.5f}) ECE({_test_stat['ece']:.5f}) PCOC({_test_stat['pcoc']:.5f})")

        if (is_best_epoch_freezed is False) and (best_val_loss is None or best_val_loss > val_loss):
            logger.info(f"Best epoch updated(validation loss): {best_epoch} ({best_val_loss:.5f}) -> {epoch} ({val_loss:.5f})")
            best_epoch = epoch
            best_val_loss = val_loss
            best_val_pred = val_pred
            best_test_pred = test_pred

        if epoch - best_epoch >= early_stopping_patience:
            logger.info(f"Freeze the best epoch to {best_epoch}.")
            is_best_epoch_freezed = True

        losses.append({'train': train_loss, 'val': val_loss, 'test': test_loss})
        val_stats.append(val_stat)
        test_stats.append(test_stat)

    result_dir = f'results/{model_name}_{task}/seed_{random_seed}/'
    if not os.path.exists(result_dir):
        os.makedirs(result_dir)

    for target_eval_task in get_target_eval_tasks(task):
        eval_stat_csv_fpath = f'{result_dir}/eval_stats_{target_eval_task}.csv'
        with open(eval_stat_csv_fpath, 'w') as fout:
            fout.write("epoch,best_epoch,train_loss,val_loss,test_loss,val_auc,val_log_loss,val_ece,val_pcoc,test_auc,test_log_loss,test_ece,test_pcoc\n")
            for epoch in range(len(losses)):
                line = [f"{epoch}"]
                line.append("1") if epoch == best_epoch else line.append("0")
                loss = losses[epoch]
                line.extend([f"{loss['train']:.5f}", f"{loss['val']:.5f}", f"{loss['test']:.5f}"])
                val_stat = val_stats[epoch][target_eval_task]
                line.extend([f"{val_stat['auc']:.5f}", f"{val_stat['log_loss']:.5f}", f"{val_stat['ece']:.5f}", f"{val_stat['pcoc']:.5f}"])
                test_stat = test_stats[epoch][target_eval_task]
                line.extend([f"{test_stat['auc']:.5f}", f"{test_stat['log_loss']:.5f}", f"{test_stat['ece']:.5f}", f"{test_stat['pcoc']:.5f}"])
                fout.write(','.join(line) + '\n')
        dump_np_array(best_val_pred[target_eval_task], f'{result_dir}/best_val_{target_eval_task}_pred.npy', np.float32)
        dump_np_array(best_test_pred[target_eval_task], f'{result_dir}/best_test_{target_eval_task}_pred.npy', np.float32)

    dump_np_array(val_data.get_search_ids(), f"{result_dir}/search_id_list_val.npy", np.int32)
    dump_np_array(test_data.get_search_ids(), f"{result_dir}/search_id_list_test.npy", np.int32)
    
    logger.info(f"Result dumped into: {result_dir}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset_name', default='AliExpress_US', choices=['AliExpress_US'])
    parser.add_argument('--dataset_path', default='./data/')
    parser.add_argument('--validation_search_id_list_path', default='./data/splits/us_validation_search_ids.txt')
    parser.add_argument('--model_name', choices=['singletask_mlp', 'shared_bottom'])
    parser.add_argument('--task', choices=['CTR', 'CTCVR', 'CVR', 'MULTI'])
    parser.add_argument('--target_epoch', type=int, default=50)
    parser.add_argument('--learning_rate', type=float, default=0.001)
    parser.add_argument('--batch_size', type=int, default=2048)
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--random_seed', type=int, default=42)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--debug', action="store_true")
    args = parser.parse_args()
    main(args.dataset_name,
         args.dataset_path,
         args.validation_search_id_list_path,
         args.model_name,
         args.task,
         args.target_epoch,
         args.learning_rate,
         args.batch_size,
         args.embed_dim,
         args.random_seed,
         args.device,
         args.debug)
