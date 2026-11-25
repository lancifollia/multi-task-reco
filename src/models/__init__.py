from models.single_task_mlp import SingleTaskMLP
from models.shared_bottom import SharedBottom
from models.esmm import ESMM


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
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    return model
