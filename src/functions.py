import time

import numpy as np
from loguru import logger


def train(train_dataloader,
          model,
          criterion,
          optimizer,
          epoch,
          device,
          task):

    assert task in ['CTR', 'CTCVR', 'CVR']

    losses = []
    for i, batch in enumerate(train_dataloader):
        batch_starting_time = time.time()
        (cate_ids, nume_feats, click_labels, conv_labels) = batch
        cate_ids = cate_ids.to(device)
        nume_feats = nume_feats.to(device)

        output = model(cate_ids, nume_feats).squeeze(-1)

        if task == 'CTR':
            click_labels = click_labels.to(device)
            loss = criterion(output, click_labels)
        else:
            conv_labels = conv_labels.to(device)
            loss = criterion(output, conv_labels)
        losses.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 1000 == 0 or i == len(train_dataloader) - 1:
            now = time.time()
            msg = f"Train epoch({epoch}) [{i}/{len(train_dataloader) - 1}] " \
                  f"Loss {loss.item():.5f} " \
                  f"Speed {len(batch) / (now - batch_starting_time):.2f} samples/sec"
            logger.info(msg)
    return np.mean(losses)


