set -x

CUDA_LAUNCH_BLOCKING=1 uv run python src/main.py \
  --model_name singletask_mlp \
  --task CTR
