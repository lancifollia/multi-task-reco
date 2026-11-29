set -x

TRITON_DEFAULT_FP_FUSION=0 CUDA_LAUNCH_BLOCKING=1 uv run python src/main.py \
  --batch_size 29 \
  --model_name mmoe \
  --task MULTI
