import torch
from torch import nn

from models.single_task_mlp import MLPBlock


class ESMM(nn.Module):

    def __init__(self,
                 num_cate_feats,
                 num_cate_embeds,
                 num_nume_feats,
                 embed_dim,
                 tower_dims):
        super().__init__()
        self.num_cate_feats = num_cate_feats
        self.num_nume_feats = num_nume_feats

        self.cate_embeds = nn.Embedding(num_cate_embeds, embed_dim)
        self.nume_linear = nn.Linear(num_nume_feats, embed_dim, bias=False)

        self.input_dim = (num_cate_feats + 1) * embed_dim

        assert len(tower_dims) == 4
        self.ctr_tower = nn.Sequential(
            MLPBlock(self.input_dim, tower_dims[0]),
            MLPBlock(tower_dims[0], tower_dims[1]),
            MLPBlock(tower_dims[1], tower_dims[2]),
            MLPBlock(tower_dims[2], tower_dims[3]),
            nn.Linear(tower_dims[3], 1, bias=True),
            nn.Sigmoid()
        )

        self.cvr_tower = nn.Sequential(
            MLPBlock(self.input_dim, tower_dims[0]),
            MLPBlock(tower_dims[0], tower_dims[1]),
            MLPBlock(tower_dims[1], tower_dims[2]),
            MLPBlock(tower_dims[2], tower_dims[3]),
            nn.Linear(tower_dims[3], 1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, cate_ids, nume_feats):
        cate_embeds = self.cate_embeds(cate_ids)
        cate_feat = torch.flatten(cate_embeds, start_dim=1, end_dim=-1)
        nume_feat = self.nume_linear(nume_feats)
        input = torch.cat((cate_feat, nume_feat), dim=1)

        ctr_out = self.ctr_tower(input).squeeze(-1)
        cvr_out = self.cvr_tower(input).squeeze(-1)
        ctcvr_out = ctr_out * cvr_out

        return ctr_out, cvr_out, ctcvr_out
