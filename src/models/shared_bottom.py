import torch
from torch import nn

from models.single_task_mlp import MLPBlock


class SharedBottom(nn.Module):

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
        self.ctr_tower_mlp1 = MLPBlock(bottom_dims[1], tower_dims[0])
        self.ctr_tower_mlp2 = MLPBlock(tower_dims[0], tower_dims[1])
        self.ctr_linear = nn.Linear(tower_dims[1], 1, bias=True)

        self.ctcvr_tower_mlp1 = MLPBlock(bottom_dims[1], tower_dims[0])
        self.ctcvr_tower_mlp2 = MLPBlock(tower_dims[0], tower_dims[1])
        self.ctcvr_linear = nn.Linear(tower_dims[1], 1, bias=True)

    def forward(self, cate_ids, nume_feats):
        cate_embeds = self.cate_embeds(cate_ids)
        cate_feat = torch.flatten(cate_embeds, start_dim=1, end_dim=-1)
        nume_feat = self.nume_linear(nume_feats)
        input = torch.cat((cate_feat, nume_feat), dim=1)

        bottom_out = self.bottom_mlp1(input)
        bottom_out = self.bottom_mlp2(bottom_out)

        ctr_out = self.ctr_tower_mlp1(bottom_out)
        ctr_out = self.ctr_tower_mlp2(ctr_out)
        ctr_out = self.ctr_linear(ctr_out)
        p_ctr = torch.sigmoid(ctr_out).squeeze(-1)

        ctcvr_out = self.ctcvr_tower_mlp1(bottom_out)
        ctcvr_out = self.ctcvr_tower_mlp2(ctcvr_out)
        ctcvr_out = self.ctcvr_linear(ctcvr_out)
        p_ctcvr = torch.sigmoid(ctcvr_out).squeeze(-1)

        p_cvr = p_ctcvr / p_ctr

        return p_ctr, p_cvr, p_ctcvr
