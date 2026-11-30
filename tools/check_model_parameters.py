from models import get_model, SUPPORTED_MODELS


def check_model_parameters():
    num_cate_feats = 15
    num_cate_embeds = 121
    num_nume_feats = 60
    embed_dim = 128
    print("## Number of total parameters")
    for model_name in SUPPORTED_MODELS:
        model = get_model(model_name, num_cate_feats, num_cate_embeds, num_nume_feats, embed_dim)
        num_total_params = sum(p.numel() for p in model.parameters())
        print(f"{model_name:>20}: {num_total_params:,}")


if __name__ == '__main__':
    check_model_parameters()
