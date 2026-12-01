from models.single_task_mlp import SingleTaskMLP
from models.shared_bottom import SharedBottom
from models.esmm import ESMM
from models.mmoe import MMoE
from models.ple import PLE


SUPPORTED_MODELS = ['singletask_mlp', 'shared_bottom', 'esmm', 'mmoe', 'ple']


def get_model(model_name, num_cate_feats, num_cate_embeds, num_nume_feats, embed_dim):
    if model_name == 'singletask_mlp':
        model = SingleTaskMLP(num_cate_feats,
                              num_cate_embeds,
                              num_nume_feats,
                              embed_dim,
                              bottom_dims=[512, 256],
                              tower_dims=[128, 64])
    elif model_name == 'shared_bottom':
        model = SharedBottom(num_cate_feats,
                             num_cate_embeds,
                             num_nume_feats,
                             embed_dim,
                             bottom_dims=[512, 256],
                             tower_dims=[128, 64])
    elif model_name == 'esmm':
        model = ESMM(num_cate_feats,
                     num_cate_embeds,
                     num_nume_feats,
                     embed_dim,
                     tower_dims=[512, 256, 128, 64])
    elif model_name == 'mmoe':
        model = MMoE(num_cate_feats,
                     num_cate_embeds,
                     num_nume_feats,
                     embed_dim,
                     num_experts=8,
                     expert_dims=[512, 256],
                     tower_dims=[128, 64])
    elif model_name == 'ple':
        model = PLE(num_cate_feats,
                    num_cate_embeds,
                    num_nume_feats,
                    embed_dim,
                    num_task_specific_experts=4,
                    num_shared_experts=4,
                    ext_expert_dims=[512],
                    cgc_expert_dims=[256],
                    tower_dims=[128, 64])
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model
