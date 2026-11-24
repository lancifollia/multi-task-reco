set -x

uv run python src/main.py \
  --batch_size 2048 \
  --model_name shared_bottom \
  --task MULTI
