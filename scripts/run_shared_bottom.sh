set -x

uv run python src/main.py \
  --batch_size 16384 \
  --model_name shared_bottom \
  --task MULTI
