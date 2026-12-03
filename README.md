# TSA-MVC

Topology-Guided Soft Assignment for Multi-View Clustering (AAAI-27). Code and results for the TSA-MVC runs in the paper's main table.

## Installation

Requires Python 3.10+ and a CUDA-capable NVIDIA GPU.

```bash
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

## Reproduce

Handwritten and UCI-Digit are included. See [data/README.md](data/README.md) for the other four datasets. Run from the repository root:

```bash
# One run on the included Handwritten dataset
python scripts/run_once.py --dataset handwritten --seed 42

# Ten seeds per available benchmark (20 runs with the included files)
python scripts/run_main_results.py
```

The paper's ACC, NMI, and ARI (mean and population SD over ten seeds) are in [`results/main_results_ddof0.csv`](results/main_results_ddof0.csv). New batch runs write to `results/reproduced_main/`.
