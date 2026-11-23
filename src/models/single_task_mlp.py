import torch
from torch import nn


class MLPBlock(nn.Module):

    def __init__(self, in_features, out_features, dropout_rate=0.2):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=True)
        self.batch_norm = nn.BatchNorm1d(out_features)
        self.relu = nn.ReLU(out_features)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, x):
        out = self.linear(x)
        out = self.batch_norm(out)
        out = self.relu(out)
        out = self.dropout(out)
        return out


class SingleTaskMLP(nn.Module):

    def __init__(self,
                 num_cate_feats,
                 num_cate_embeds,
                 num_nume_feats,
                 embed_dim,
                 bottom_dims,
                 tower_dims):
        super().__init__()
        self.num_cate_feats = num_cate_feats
        self.num_nume_feats = num_nume_feats

        self.cate_embeds = nn.Embedding(num_cate_embeds, embed_dim)
        self.nume_linear = nn.Linear(num_nume_feats, embed_dim, bias=False)

        assert len(bottom_dims) == 2
        self.input_dim = (num_cate_feats + 1) * embed_dim
        self.bottom_mlp1 = MLPBlock(self.input_dim, bottom_dims[0])
        self.bottom_mlp2 = MLPBlock(bottom_dims[0], bottom_dims[1])

        assert len(tower_dims) == 2
        self.tower_mlp1 = MLPBlock(bottom_dims[1], tower_dims[0])
        self.tower_mlp2 = MLPBlock(tower_dims[0], tower_dims[1])

        self.last_linear = nn.Linear(tower_dims[1], 1, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, cate_ids, nume_feats):
        cate_embeds = self.cate_embeds(cate_ids)
        cate_feat = torch.flatten(cate_embeds, start_dim=1, end_dim=-1)
        nume_feat = self.nume_linear(nume_feats)
        input = torch.cat((cate_feat, nume_feat), dim=1)

        out = self.bottom_mlp1(input)
        out = self.bottom_mlp2(out)

        out = self.tower_mlp1(out)
        out = self.tower_mlp2(out)

        out = self.last_linear(out)
        out = self.sigmoid(out)        

        return out
