import torch
from torch import nn

from models.single_task_mlp import MLPBlock


class GatingBlock(nn.Module):

    def __init__(self, input_dim, num_experts):
        super().__init__()
        self.linear = nn.Linear(input_dim, num_experts)
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        out = self.linear(x)
        out = self.softmax(out)
        return out


class ExpertBlock(nn.Module):

    def __init__(self, input_dim, expert_dims):
        super().__init__()

        assert len(expert_dims) > 0
        self.mlps = nn.Sequential()
        for i in range(len(expert_dims)):
            _input_dim = input_dim if i == 0 else expert_dims[i-1]
            self.mlps.append(MLPBlock(_input_dim, expert_dims[i]))

    def forward(self, x):
        return self.mlps(x)


class MMoE(nn.Module):

    def __init__(self,
                 num_cate_feats,
                 num_cate_embeds,
                 num_nume_feats,
                 embed_dim,
                 num_experts,
                 expert_dims,
                 tower_dims):
        super().__init__()
        self.num_cate_feats = num_cate_feats
        self.num_nume_feats = num_nume_feats

        self.cate_embeds = nn.Embedding(num_cate_embeds, embed_dim)
        self.nume_linear = nn.Linear(num_nume_feats, embed_dim, bias=False)

        self.input_dim = (num_cate_feats + 1) * embed_dim
        self.num_experts = num_experts

        self.experts = nn.ModuleList([ExpertBlock(self.input_dim, expert_dims) for _ in range(self.num_experts)])

        self.ctr_gate = GatingBlock(self.input_dim, self.num_experts)
        self.ctcvr_gate = GatingBlock(self.input_dim, self.num_experts)

        assert len(tower_dims) == 2
        self.ctr_tower_mlp1 = MLPBlock(expert_dims[1], tower_dims[0])
        self.ctr_tower_mlp2 = MLPBlock(tower_dims[0], tower_dims[1])
        self.ctr_linear = nn.Linear(tower_dims[1], 1, bias=True)

        self.ctcvr_tower_mlp1 = MLPBlock(expert_dims[1], tower_dims[0])
        self.ctcvr_tower_mlp2 = MLPBlock(tower_dims[0], tower_dims[1])
        self.ctcvr_linear = nn.Linear(tower_dims[1], 1, bias=True)

    def forward(self, cate_ids, nume_feats):
        cate_embeds = self.cate_embeds(cate_ids)
        cate_feat = torch.flatten(cate_embeds, start_dim=1, end_dim=-1)
        nume_feat = self.nume_linear(nume_feats)
        input = torch.cat((cate_feat, nume_feat), dim=1)

        expert_out = torch.stack([e(input) for e in self.experts], dim=1)

        ctr_gate_out = self.ctr_gate(input)
        ctcvr_gate_out = self.ctcvr_gate(input)

        ctr_gated = torch.bmm(ctr_gate_out.unsqueeze(1), expert_out).squeeze(1)
        ctcvr_gated = torch.bmm(ctcvr_gate_out.unsqueeze(1), expert_out).squeeze(1)

        ctr_out = self.ctr_tower_mlp1(ctr_gated)
        ctr_out = self.ctr_tower_mlp2(ctr_out)
        ctr_out = self.ctr_linear(ctr_out)
        p_ctr = torch.sigmoid(ctr_out).squeeze(-1)

        ctcvr_out = self.ctcvr_tower_mlp1(ctcvr_gated)
        ctcvr_out = self.ctcvr_tower_mlp2(ctcvr_out)
        ctcvr_out = self.ctcvr_linear(ctcvr_out)
        p_ctcvr = torch.sigmoid(ctcvr_out).squeeze(-1)

        return p_ctr, None, p_ctcvr
