import torch
from torch import nn
from loguru import logger


class Platt(nn.Module):

    def __init__(self):
        super().__init__()
        self.alpha = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
        self.beta = nn.Parameter(torch.tensor([0.0], dtype=torch.float64))

    def forward(self, pred):
        out = self.alpha * pred + self.beta
        return torch.sigmoid(out)


def train_platt(labels, preds, epochs=50, learning_rate=1, device='cuda:0'):
    model = Platt().to(device)
    criterion = nn.BCELoss().to(device)
    optimizer = torch.optim.LBFGS(model.parameters(), lr = learning_rate)

    preds = torch.tensor(preds, dtype=torch.float64).unsqueeze(-1).to(device)
    logits = torch.logit(preds)
    labels = torch.tensor(labels, dtype=torch.float64).unsqueeze(-1).to(device)

    model.train()
    for _ in range(epochs):
        def closure():
            cali_preds = model(logits)
            loss = criterion(cali_preds, labels)
            optimizer.zero_grad()
            loss.backward()
            return loss
        optimizer.step(closure)

    return model


def pred_platt(inputs, model, device):
    with torch.no_grad():
        inputs = torch.tensor(inputs, dtype=torch.float64).unsqueeze(-1).to(device)
        logits = torch.logit(inputs)
        preds = model(logits).squeeze(1).cpu().numpy()
        return preds
