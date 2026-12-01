# Sequential Rec Noise Benchmark

Comparative analysis of deep sequential recommenders under interaction noise
(MovieLens-1M). Built with PyTorch and RecBole.

## Main files

| File / folder | Role |
|------|------|
| `train_model.py` | **Use this** — train any model on clean or noisy data |
| `inject_noise.py` | Build noisy datasets (also called automatically by `train_model.py`) |
| `models/` | Custom model **code** (`fmlp_rec.py`, `sig4rec.py`) — like RecBole’s `model/` |
| `props/model/` | Custom model **YAML** (`FMLPRec.yaml`, `Sig4Rec.yaml`) — like RecBole’s `properties/model/` |
| `log_results.py` | Append / summarise runs in `results/results.csv` |
| `setup_environment.sh` | Install dependencies (local, Colab, or Kaggle) |
| `requirements.txt` | Python packages |
| `train_baseline.py` | Older SASRec-only script (kept for ml-1m download helper). Prefer `train_model.py`. |

Custom models follow RecBole’s split: network in `.py`, hyperparameters in `.yaml`.

## Setup

```bash
git clone https://github.com/Rev-M007/sequential-rec-noise-benchmark.git
cd sequential-rec-noise-benchmark

chmod +x setup_environment.sh
./setup_environment.sh
source .venv/bin/activate   # local only; skip on Colab/Kaggle
```

Check GPU:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

## Run on Kaggle (recommended)

1. New notebook → **GPU T4** → **Internet on**
2. Clone + install, then train with progress bars, AMP, and CSV under `/kaggle/working`:

```python
!git clone https://github.com/Rev-M007/sequential-rec-noise-benchmark.git
%cd sequential-rec-noise-benchmark
!bash setup_environment.sh

# Full 200 epochs (stopping_step=200 disables early stop). Seq length 128 (>100).
!rm -f /kaggle/working/results.csv
!python -u train_model.py --model SASRec --dataset ml-1m --gpu_id 0 \
  --epochs 200 --stopping_step 200 \
  --train_batch_size 2048 --MAX_ITEM_LIST_LENGTH 128 \
  --results_csv /kaggle/working/results.csv
```

What you should see:
- `[config] epochs=200 stopping_step=200 ...`
- **tqdm bars** `Train 0` … `Train 199`
- `Run appended to /kaggle/working/results.csv` and `CSV now has N data row(s)`

Speed tips on T4:
- Prefer `--train_batch_size 2048` (try `4096` if no OOM)
- Prefer `--MAX_ITEM_LIST_LENGTH 128` (still >100 for dense MovieLens)
- First run builds/caches dataloaders under `saved/`; later runs are much faster
- ~200 epochs × ~15s ≈ **50 minutes per model**

## Run on a local GPU

Default batch size is **1024**. Use `--gpu_id 0` (or `1`, `2`, …).

```bash
python train_model.py --model SASRec --dataset ml-1m --gpu_id 0
python train_model.py --model SASRec --dataset ml-1m --gpu_id 0 --train_batch_size 2048
python train_model.py --model SASRec --dataset ml-1m-ins20 --gpu_id 0
python train_model.py --model SASRec --dataset ml-1m-del10 --gpu_id 0
```

### All models (clean ml-1m)

```bash
python train_model.py --model SASRec   --dataset ml-1m --gpu_id 0 --train_batch_size 1024
python train_model.py --model GRU4Rec  --dataset ml-1m --gpu_id 0 --train_batch_size 1024
python train_model.py --model BERT4Rec --dataset ml-1m --gpu_id 0 --train_batch_size 1024
python train_model.py --model FMLPRec  --dataset ml-1m --gpu_id 0 --train_batch_size 1024
python train_model.py --model Sig4Rec  --dataset ml-1m --gpu_id 0 --train_batch_size 1024
```

**Models:** `SASRec`, `GRU4Rec`, `BERT4Rec`, `FMLPRec`, `Sig4Rec`

**Noise names:** `ml-1m-ins10` / `ins20` / `ins30`, `ml-1m-del10` / `del20` / `del30`

```bash
python inject_noise.py --all
```

## Default settings

- Sequence length: **200** (use **128** on Kaggle T4 if you need speed; still >100)
- Embedding size: **64**
- Train batch size: **1024**
- Mixed precision (AMP): **on** when CUDA is available
- Progress bars: **on**
- Dataset/dataloader cache: **on** (saved under `./saved/`)
- Metrics: **NDCG@10**, **Recall@10**, **Hit@10** (also @20)
- Max epochs: **200**
- Early-stopping patience: **200** (runs all epochs by default; lower `--stopping_step` to stop early)

## Results

Each finished run is appended to `results/results.csv` (or `--results_csv`).
CSV logging no longer depends on RecBole’s log file (important on Kaggle).

```bash
python log_results.py summary --csv results/results.csv --metric ndcg@10
```

## Notes for reviewers

- Datasets, logs, and checkpoints are **not** in git (see `.gitignore`).
- Use **`train_model.py`** for all experiments. `train_baseline.py` is legacy.
