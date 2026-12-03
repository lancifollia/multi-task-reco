set -x

uv run python tools/eval_with_bootstrap.py --task CTR --base_model_name singletask_mlp_CTR --target_model_names mmoe_MULTI,ple_MULTI --n_repeat 1000
uv run python tools/eval_with_bootstrap.py --task CTCVR --base_model_name singletask_mlp_CTCVR --target_model_names mmoe_MULTI,ple_MULTI --n_repeat 1000

uv run python tools/eval_with_bootstrap.py --task CTR --base_model_name shared_bottom_MULTI --target_model_names mmoe_MULTI,ple_MULTI --n_repeat 1000
uv run python tools/eval_with_bootstrap.py --task CTCVR --base_model_name shared_bottom_MULTI --target_model_names mmoe_MULTI,ple_MULTI --n_repeat 1000

uv run python tools/eval_with_bootstrap.py --task CVR --base_model_name singletask_mlp_CVR --target_model_names esmm_MULTI --n_repeat 1000

uv run python tools/eval_with_bootstrap.py --task CTCVR --base_model_name singletask_mlp_multiplied_CTCVR --target_model_names esmm_MULTI --n_repeat 1000
