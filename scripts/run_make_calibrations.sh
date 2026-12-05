set -x

uv run python tools/calc_calibrated_preds.py --task CTR --model_name singletask_mlp_CTR --cali_model_name platt
