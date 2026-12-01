set -x

export TRITON_DEFAULT_FP_FUSION=1

for seed in 42 43 44 45 46
do
    uv run python src/main.py --batch_size 2048 --model_name singletask_mlp --task CTR --random_seed ${seed}
    uv run python src/main.py --batch_size 2048 --model_name singletask_mlp --task CTCVR --random_seed ${seed}
    uv run python src/main.py --batch_size 2048 --model_name singletask_mlp --task CVR --random_seed ${seed}
    uv run python src/main.py --batch_size 2048 --model_name shared_bottom --task MULTI --random_seed ${seed}
    uv run python src/main.py --batch_size 2048 --model_name esmm --task MULTI --random_seed ${seed}
    uv run python src/main.py --batch_size 2048 --model_name mmoe --task MULTI --random_seed ${seed}
    uv run python src/main.py --batch_size 2048 --model_name ple --task MULTI --random_seed ${seed}
done
