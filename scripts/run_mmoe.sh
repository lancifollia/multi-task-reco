set -x

TRITON_DEFAULT_FP_FUSION=0 uv run python src/main.py \
  --batch_size 2048 \
  --model_name mmoe \
  --task MULTI
