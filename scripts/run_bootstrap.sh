set -x

uv run python tools/eval_with_bootstrap.py \
  --task CTR \
  --base_model_name singletask_mlp_CTR \
  --target_model_names mmoe_MULTI,ple_MULTI \
  --n_repeat 10
