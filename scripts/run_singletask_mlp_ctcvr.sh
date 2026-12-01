set -x

export TRITON_DEFAULT_FP_FUSION=1

uv run python src/main.py \
  --batch_size 2048 \
  --model_name singletask_mlp \
  --task CTCVR
