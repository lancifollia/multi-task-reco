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

        if task == 'MULTI':
            ctr_output, cvr_output = model(cate_ids, nume_feats)
            ctr_loss = criterion(ctr_output.squeeze(-1), click_labels.to(device))
            cvr_loss = criterion(cvr_output.squeeze(-1), conv_labels.to(device))
            loss = (ctr_loss + cvr_loss) / 2
        else:
            output = model(cate_ids, nume_feats).squeeze(-1)
            if task == 'CTR':
                labels = click_labels.to(device)
            else:
                labels = conv_labels.to(device)
            loss = criterion(output, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

        if i % 3000 == 0 or i == len(train_dataloader) - 1:
            now = time.time()
            msg = f"Train epoch({epoch}) [{i}/{len(train_dataloader) - 1}] " \
                  f"Loss {loss.item():.5f} " \
                  f"Speed {len(batch) / (now - batch_starting_time):.2f} samples/sec"
            logger.info(msg)
    return np.mean(losses)


def validate(val_dataloader,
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
    total_labels = []
    total_preds = []
    for i, batch in enumerate(val_dataloader):
        batch_starting_time = time.time()
        (cate_ids, nume_feats, click_labels, conv_labels) = batch
        cate_ids = cate_ids.to(device)
        nume_feats = nume_feats.to(device)

        if task == 'MULTI':
            ctr_output, cvr_output = model(cate_ids, nume_feats)
            ctr_loss = criterion(ctr_output, click_labels.to(device))
            cvr_loss = criterion(cvr_output, conv_labels.to(device))
            loss = (ctr_loss + cvr_loss) / 2
            total_labels.extend(conv_labels.tolist())
            total_preds.extend((ctr_output * cvr_output).tolist())
        else:
            output = model(cate_ids, nume_feats).squeeze(-1)
            if task == 'CTR':
                labels = click_labels.to(device)
            else:
                labels = conv_labels.to(device)
            loss = criterion(output, labels)
            total_labels.extend(labels.tolist())
            total_preds.extend(output.tolist())

        losses.append(loss.item())

        if i % 3000 == 0 or i == len(val_dataloader) - 1:
            now = time.time()
            msg = f"{data_type} epoch({epoch}) [{i}/{len(val_dataloader) - 1}] " \
                  f"Loss {loss.item():.5f} " \
                  f"Speed {len(batch) / (now - batch_starting_time):.2f} samples/sec"
            logger.info(msg)

    total_labels = np.array(total_labels)
    total_preds = np.array(total_preds)
    eval_stats = {
        'auc': auc(total_labels, total_preds),
        'log_loss': log_loss(total_labels, total_preds),
        'pcoc': pcoc(total_labels, total_preds),
        'ece': ece(total_labels, total_preds)
    }
    return eval_stats, np.mean(losses), total_preds
