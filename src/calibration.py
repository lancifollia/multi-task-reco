import torch
from torch import nn
from loguru import logger


class Platt(nn.Module):

    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.randn((1,)))
        self.beta = nn.Parameter(torch.randn((1,)))

    def forward(self, pred):
        out = self.alpha * pred + self.beta
        return torch.sigmoid(out)


def train_platt(labels, preds, epochs=50000, learning_rate=0.001, device='cuda:0'):
    model = Platt().to(device)
    criterion = nn.BCELoss().to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr = learning_rate,
                                 weight_decay=1e-6)

    preds = torch.tensor(preds, dtype=torch.float64).unsqueeze(-1).to(device)
    labels = torch.tensor(labels, dtype=torch.float64).unsqueeze(-1).to(device)

    model.train()
    logging_interval = int(epochs / 10)
    for i in range(epochs):
        cali_preds = model(preds)
        loss = criterion(cali_preds, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if i % logging_interval == 0 or i == epochs-1:
            logger.info(f"epoch({i}) training loss({loss:.7f})")

    return model


def pred_platt(inputs, model, device):
    with torch.no_grad():
        inputs = torch.tensor(inputs, dtype=torch.float64).unsqueeze(-1).to(device)
        preds = model(inputs).squeeze(1).cpu().numpy()
        return preds
