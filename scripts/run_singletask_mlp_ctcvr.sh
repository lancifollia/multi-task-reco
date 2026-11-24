set -x

uv run python src/main.py \
  --batch_size 2048 \
  --model_name singletask_mlp \
  --task CTCVR
