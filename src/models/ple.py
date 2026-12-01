import torch
from torch import nn

from models.single_task_mlp import MLPBlock
from models.mmoe import GatingBlock, ExpertBlock


class PLE(nn.Module):
    """Progressive Layered Extraction Model"""

    def __init__(self,
                 num_cate_feats,
                 num_cate_embeds,
                 num_nume_feats,
                 embed_dim,
                 num_task_specific_experts,
                 num_shared_experts,
                 ext_expert_dims,
                 cgc_expert_dims,
                 tower_dims):
        super().__init__()
        self.num_cate_feats = num_cate_feats
        self.num_nume_feats = num_nume_feats

        self.cate_embeds = nn.Embedding(num_cate_embeds, embed_dim)
        self.nume_linear = nn.Linear(num_nume_feats, embed_dim, bias=False)

        self.input_dim = (num_cate_feats + 1) * embed_dim
        self.num_task_specific_experts = num_task_specific_experts
        self.num_shared_experts = num_shared_experts

        # Extraction Network Layer
        assert len(ext_expert_dims) > 0
        self.ext_ctr_experts = nn.ModuleList([ExpertBlock(self.input_dim, ext_expert_dims)
                                              for _ in range(self.num_task_specific_experts)])
        self.ext_ctcvr_experts = nn.ModuleList([ExpertBlock(self.input_dim, ext_expert_dims)
                                                for _ in range(self.num_task_specific_experts)])
        self.ext_shared_experts = nn.ModuleList([ExpertBlock(self.input_dim, ext_expert_dims)
                                                 for _ in range(self.num_shared_experts)])
        self.ext_ctr_gate = GatingBlock(self.input_dim,
                                        (self.num_task_specific_experts + self.num_shared_experts))
        self.ext_ctcvr_gate = GatingBlock(self.input_dim,
                                          (self.num_task_specific_experts + self.num_shared_experts))
        self.ext_shared_gate = GatingBlock(self.input_dim,
                                           (2 * self.num_task_specific_experts + self.num_shared_experts))

        # Customized Gate Control Layer
        assert len(cgc_expert_dims) > 0
        self.cgc_ctr_experts = nn.ModuleList([ExpertBlock(ext_expert_dims[-1], cgc_expert_dims)
                                              for _ in range(self.num_task_specific_experts)])
        self.cgc_ctcvr_experts = nn.ModuleList([ExpertBlock(ext_expert_dims[-1], cgc_expert_dims)
                                                for _ in range(self.num_task_specific_experts)])
        self.cgc_shared_experts = nn.ModuleList([ExpertBlock(ext_expert_dims[-1], cgc_expert_dims)
                                                 for _ in range(self.num_shared_experts)])
        self.cgc_ctr_gate = GatingBlock(ext_expert_dims[-1],
                                        (self.num_task_specific_experts + self.num_shared_experts))
        self.cgc_ctcvr_gate = GatingBlock(ext_expert_dims[-1],
                                          (self.num_task_specific_experts + self.num_shared_experts))

        # Towers
        assert len(tower_dims) == 2
        self.ctr_tower_mlp1 = MLPBlock(cgc_expert_dims[-1], tower_dims[0])
        self.ctr_tower_mlp2 = MLPBlock(tower_dims[0], tower_dims[1])
        self.ctr_linear = nn.Linear(tower_dims[1], 1, bias=True)

        self.ctcvr_tower_mlp1 = MLPBlock(cgc_expert_dims[-1], tower_dims[0])
        self.ctcvr_tower_mlp2 = MLPBlock(tower_dims[0], tower_dims[1])
        self.ctcvr_linear = nn.Linear(tower_dims[1], 1, bias=True)

    def forward(self, cate_ids, nume_feats):
        cate_embeds = self.cate_embeds(cate_ids)
        cate_feat = torch.flatten(cate_embeds, start_dim=1, end_dim=-1)
        nume_feat = self.nume_linear(nume_feats)
        input = torch.cat((cate_feat, nume_feat), dim=1)

        # Extraction Network Layer
        ext_ctr_expert_out = torch.stack([e(input) for e in self.ext_ctr_experts], dim=1)
        ext_ctcvr_expert_out = torch.stack([e(input) for e in self.ext_ctcvr_experts], dim=1)
        ext_shared_expert_out = torch.stack([e(input) for e in self.ext_shared_experts], dim=1)

        ext_ctr_gate_out = self.ext_ctr_gate(input)
        ext_ctcvr_gate_out = self.ext_ctcvr_gate(input)
        ext_shared_gate_out = self.ext_shared_gate(input)

        ext_ctr_gated = torch.bmm(ext_ctr_gate_out.unsqueeze(1),
                                  torch.cat((ext_ctr_expert_out, ext_shared_expert_out), dim=1))\
                             .squeeze(1)
        ext_ctcvr_gated = torch.bmm(ext_ctcvr_gate_out.unsqueeze(1),
                                    torch.cat((ext_ctcvr_expert_out, ext_shared_expert_out), dim=1))\
                               .squeeze(1)
        ext_shared_gated = torch.bmm(ext_shared_gate_out.unsqueeze(1),
                                  torch.cat((ext_ctr_expert_out,
                                             ext_ctcvr_expert_out,
                                             ext_shared_expert_out), dim=1))\
                                .squeeze(1)

        # Customized Gate Control Layer
        cgc_ctr_expert_out = torch.stack([e(ext_ctr_gated) for e in self.cgc_ctr_experts], dim=1)
        cgc_ctcvr_expert_out = torch.stack([e(ext_ctcvr_gated) for e in self.cgc_ctcvr_experts], dim=1)
        cgc_shared_expert_out = torch.stack([e(ext_shared_gated) for e in self.cgc_shared_experts], dim=1)

        cgc_ctr_gate_out = self.cgc_ctr_gate(ext_ctr_gated)
        cgc_ctcvr_gate_out = self.cgc_ctcvr_gate(ext_ctcvr_gated)

        cgc_ctr_gated = torch.bmm(cgc_ctr_gate_out.unsqueeze(1),
                                  torch.cat((cgc_ctr_expert_out, cgc_shared_expert_out), dim=1))\
                             .squeeze(1)
        cgc_ctcvr_gated = torch.bmm(cgc_ctcvr_gate_out.unsqueeze(1),
                                    torch.cat((cgc_ctcvr_expert_out, cgc_shared_expert_out), dim=1))\
                               .squeeze(1)

        # Towers
        ctr_out = self.ctr_tower_mlp1(cgc_ctr_gated)
        ctr_out = self.ctr_tower_mlp2(ctr_out)
        ctr_out = self.ctr_linear(ctr_out)
        p_ctr = torch.sigmoid(ctr_out).squeeze(-1)

        ctcvr_out = self.ctcvr_tower_mlp1(cgc_ctcvr_gated)
        ctcvr_out = self.ctcvr_tower_mlp2(ctcvr_out)
        ctcvr_out = self.ctcvr_linear(ctcvr_out)
        p_ctcvr = torch.sigmoid(ctcvr_out).squeeze(-1)

        return p_ctr, None, p_ctcvr
