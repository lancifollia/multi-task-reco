import time

import numpy as np
from loguru import logger

from metric import auc, log_loss, pcoc, ece


def train(train_dataloader,
          model,
          criterion,
          optimizer,
          epoch,
          device,
          task):
    assert task in ['CTR', 'CTCVR', 'CVR', 'MULTI']

    model.train()
    losses = []
    for i, batch in enumerate(train_dataloader):
        batch_starting_time = time.time()
        (cate_ids, nume_feats, click_labels, conv_labels) = batch
        cate_ids = cate_ids.to(device)
        nume_feats = nume_feats.to(device)
        click_labels = click_labels.to(device)
        conv_labels = conv_labels.to(device)

        if task == 'MULTI':
            ctr_output, _, ctcvr_output = model(cate_ids, nume_feats)
            ctr_loss = criterion(ctr_output, click_labels)
            ctcvr_loss = criterion(ctcvr_output, conv_labels)
            loss = (ctr_loss + ctcvr_loss) / 2
        else:
            output = model(cate_ids, nume_feats)
            if task == 'CTR':
                labels = click_labels
            else:
                labels = conv_labels
            loss = criterion(output, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if i % 3000 == 0 or i == len(train_dataloader) - 1:
            now = time.time()
            msg = f"Train epoch({epoch}) [{i}/{len(train_dataloader) - 1}] " \
                  f"Loss {loss.item():.5f} " \
                  f"Speed {len(click_labels) / (now - batch_starting_time):.2f} samples/sec"
            logger.info(msg)
    return np.mean(losses)


def evaluate(val_dataloader,
             data_type,
             model,
             criterion,
             epoch,
             device,
             task):
    assert task in ['CTR', 'CTCVR', 'CVR', 'MULTI']
    assert data_type in ['val', 'test']
    data_type = 'Validation' if data_type == 'val' else 'Test'

    model.eval()
    losses = []
    total_labels = {'CTR': [], 'CVR': [], 'CVR-clicked': [], 'CTCVR': []}
    total_preds = {'CTR': [], 'CVR': [], 'CVR-clicked': [], 'CTCVR': []}
    for i, batch in enumerate(val_dataloader):
        batch_starting_time = time.time()
        (cate_ids, nume_feats, click_labels, conv_labels) = batch
        cate_ids = cate_ids.to(device)
        nume_feats = nume_feats.to(device)
        click_labels = click_labels.to(device)
        conv_labels = conv_labels.to(device)

        if task == 'MULTI':
            ctr_output, cvr_output, ctcvr_output = model(cate_ids, nume_feats)
            ctr_loss = criterion(ctr_output, click_labels)
            ctcvr_loss = criterion(ctcvr_output, conv_labels)
            loss = (ctr_loss + ctcvr_loss) / 2
            total_labels['CTR'].extend(click_labels.tolist())
            total_preds['CTR'].extend(ctr_output.tolist())
            total_labels['CTCVR'].extend(conv_labels.tolist())
            total_preds['CTCVR'].extend(ctcvr_output.tolist())

            if cvr_output is not None:
                clicked_event_indices = (click_labels == 1)
                clicked_cvr_output = cvr_output[clicked_event_indices]
                clicked_conv_labels = conv_labels[clicked_event_indices]
                total_labels['CVR'].extend(conv_labels.tolist())
                total_preds['CVR'].extend(cvr_output.tolist())
                total_labels['CVR-clicked'].extend(clicked_conv_labels.tolist())
                total_preds['CVR-clicked'].extend(clicked_cvr_output.tolist())
        else:
            output = model(cate_ids, nume_feats)
            if task == 'CTR':
                loss = criterion(output, click_labels)
                total_labels['CTR'].extend(click_labels.tolist())
                total_preds['CTR'].extend(output.tolist())
            elif task == 'CVR':
                clicked_event_indices = (click_labels == 1)
                clicked_output = output[clicked_event_indices]
                clicked_labels = conv_labels[clicked_event_indices]
                loss = criterion(clicked_output, clicked_labels)
                total_labels['CVR'].extend(conv_labels.tolist())
                total_preds['CVR'].extend(output.tolist())
                total_labels['CVR-clicked'].extend(clicked_labels.tolist())
                total_preds['CVR-clicked'].extend(clicked_output.tolist())
            else:
                loss = criterion(output, conv_labels)
                total_labels['CTCVR'].extend(conv_labels.tolist())
                total_preds['CTCVR'].extend(output.tolist())

        losses.append(loss.item())

        if i % 3000 == 0 or i == len(val_dataloader) - 1:
            now = time.time()
            msg = f"{data_type} epoch({epoch}) [{i}/{len(val_dataloader) - 1}] " \
                  f"Loss {loss.item():.5f} " \
                  f"Speed {len(click_labels) / (now - batch_starting_time):.2f} samples/sec"
            logger.info(msg)

    eval_stats = {}
    total_labels = {k: np.array(total_labels[k]) for k in total_labels}
    total_preds = {k: np.array(total_preds[k]) for k in total_preds}
    for _task in ['CTR', 'CTCVR', 'CVR', 'CVR-clicked']:
        labels = total_labels[_task]
        preds = total_preds[_task]
        if len(labels) == 0 or len(preds) == 0:
            eval_stats[_task] = None
        else:
            eval_stats[_task] = {
                'auc': auc(labels, preds),
                'log_loss': log_loss(labels, preds),
                'pcoc': pcoc(labels, preds),
                'ece': ece(labels, preds)
            }
    return eval_stats, np.mean(losses), total_preds
