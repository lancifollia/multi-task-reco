set -x

uv run python tools/calc_calibrated_preds.py --task CTR --model_name singletask_mlp_CTR --cali_model_name platt
uv run python tools/calc_calibrated_preds.py --task CTR --model_name shared_bottom_MULTI --cali_model_name platt
uv run python tools/calc_calibrated_preds.py --task CTR --model_name mmoe_MULTI --cali_model_name platt
uv run python tools/calc_calibrated_preds.py --task CTR --model_name ple_MULTI --cali_model_name platt

uv run python tools/calc_calibrated_preds.py --task CTCVR --model_name singletask_mlp_CTCVR --cali_model_name platt
uv run python tools/calc_calibrated_preds.py --task CTCVR --model_name shared_bottom_MULTI --cali_model_name platt
uv run python tools/calc_calibrated_preds.py --task CTCVR --model_name mmoe_MULTI --cali_model_name platt
uv run python tools/calc_calibrated_preds.py --task CTCVR --model_name ple_MULTI --cali_model_name platt

uv run python tools/calc_calibrated_preds.py --task CVR-clicked --model_name singletask_mlp_CVR --cali_model_name platt
uv run python tools/calc_calibrated_preds.py --task CVR-clicked --model_name esmm_MULTI --cali_model_name platt

uv run python tools/calc_calibrated_preds.py --task CTCVR --model_name singletask_mlp_multiplied_CTCVR --cali_model_name platt
uv run python tools/calc_calibrated_preds.py --task CTCVR --model_name esmm_MULTI --cali_model_name platt
