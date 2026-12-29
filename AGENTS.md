# ChronosAD — AGENTS.md

This file describes how ChronosAD is structured, how dataset utilities are added, and how to run verification tests. It is intended for AI agents and developers working in this repository.

## Project overview

ChronosAD adapts Amazon's Chronos forecasting model to anomaly detection. It forecasts whether an industrial machine (or other time series source) outputs `0` for a normal segment or `1` for an anomaly segment.

Pipeline (two-stage):
1. **Embedding stage**: The Chronos foundation model (`amazon/chronos-t5-large`) embeds each time-bin window into a feature vector + scale.
2. **Classification stage**: A `ChronosLSTM` (BiLSTM + Multi-Head Attention + linear head) classifies each embedded window as normal (`0`) or anomaly (`1`).

## Repository layout

```
ChronosAD/
├── main.py                     # Entry point: dataset selection, training, evaluation
├── requirements.txt            # Python dependencies
├── README.md                   # Original project README
├── AGENTS.md                   # This file
├── datasets/                   # Raw datasets, one folder per dataset
│   ├── cwru/
│   │   ├── raw/                # *.mat files
│   │   └── ...
│   └── comcat/                 # NEW: ComCat earthquake catalog CSV(s)
├── utils/                      # Dataset utilities, one file per dataset
│   ├── utils.py                # Shared helpers (windowing, caching, qualitative results)
│   ├── cwru_utilities.py
│   ├── comcat_utils.py         # NEW: ComCat earthquake dataset generator
│   └── ...                     # other dataset utils
├── src/chronos/                # Chronos foundation model pipeline
├── models/
│   ├── lstm_atn.py             # ChronosLSTM + GeneralLinearModel + SWaTLinearModel
│   └── lstm.py
└── qualitative_results/        # Saved diagnostic plots
```

## Key conventions

### 1. Dataset utility contract

Every `utils/<name>_utils.py` must expose a generator function:

```python
def <name>_dataset_generator(path: str, context: int, **kwargs):
    """Yields (file_name, dataframe) pairs."""
    ...
    yield (file_name, df)
```

The returned `dataframe` must have:
- Feature columns (any numeric columns, **excluding** `class`)
- A `class` column: `0` = normal, `1` = anomaly
- Rows represent fixed-size windows produced by `create_windowed_dataframe(df, context)` from `utils/utils.py`

`create_windowed_dataframe(data, window_size, last_skip=True)` groups every `window_size` consecutive rows into one row; each feature column becomes an array of `window_size` values, and `class` takes the label of the first row in the window.

### 2. Registering a new dataset in `main.py`

1. Import the generator at the top of `main.py`:
   ```python
   from utils.comcat_utils import comcat_dataset_generator
   ```
2. Add an `elif` branch:
   ```python
   elif args.dataset_name.lower() in ("comcat", "italy", "switzerland", "japan"):
       dataGenerator = comcat_dataset_generator(
           path=args.dataset_path,
           context=args.context,
           bin_size_days=args.bin_size_days,
           mag_threshold=args.mag_threshold,
           anomaly_rate=args.anomaly_rate,
           normalize=args.normalize,
       )
   ```
3. For multi-region training, use `--dataset_names` and `--dataset_paths` instead of `--dataset_name`/`--dataset_path`.
4. The dataset folder (`datasets/comcat/`) is passed via `--dataset_path`.
5. Optional: pass `--bin_size_days`, `--mag_threshold`, `--anomaly_rate`, or `--normalize` to control labeling and preprocessing.

### 3. Running a verification test

```bash
python main.py \
  --dataset_path ./datasets/comcat/ \
  --model ChronosLSTM \
  --dataset_name comcat \
  --batch_size 32 \
  --context <context> \
  --num_epochs <epochs> \
  --learning_rate 0.001 \
  --gpu_idx 0 \
  --qualitative_results
```

### 4. Caching

Chronos embeddings are cached under `.cache/<dataset_name>/<filename>_<context>.cache` as pickle files. To force re-embedding, delete the cache file.

### 5. ChronosLSTM model

Each feature column is treated as an independent channel. The model embeds each column's context-window via Chronos, passes it through a BiLSTM + attention block, then feeds all channels into a linear head that outputs a single logit (BCEWithLogitsLoss). The number of channels is inferred from `train_X.shape[1]`.

## ComCat earthquake dataset

**File**: `utils/comcat_utils.py`
**Function**: `comcat_dataset_generator(path, context, bin_size_days=90, mag_threshold=3.0, anomaly_rate=None, normalize=False)`
**Dataset names**: `'comcat'`, `'italy'`, `'switzerland'`, `'japan'` (all use the same generator)
**Folder**: `datasets/comcat/` (training) and `datasets/comcat/tests/<name>/` (cross-test)

Processing steps:
1. Load a USGS ComCat CSV (columns: `time`, `depth`, `mag`, etc.).
2. Convert `time` (ISO 8601) to days since first event.
3. Bin into `bin_size_days` intervals.
4. Compute per-bin features: `event_count`, `max_magnitude`, `mean_magnitude`, `mean_depth`, `log_moment` (log10 seismic moment).
5. Label anomalies using one of two modes:
   - **Fixed threshold** (default): `class = 1` if `max_magnitude > mag_threshold` in the bin, else `0`.
   - **Percentile-based** (when `anomaly_rate` is set, e.g., 0.2): the top `anomaly_rate` fraction of bins by `max_magnitude` are labeled anomaly, guaranteeing both classes exist regardless of regional seismicity rates.
6. Optionally z-score normalize feature columns (`--normalize`).
7. Apply `create_windowed_dataframe(df, context)` and yield `(fileName, df)`.

### CLI arguments for ComCat

| Argument | Default | Description |
|----------|---------|-------------|
| `--bin_size_days` | 30.0 | Time bin size in days |
| `--mag_threshold` | 3.5 | Magnitude threshold for anomaly labeling |
| `--anomaly_rate` | None | If set (e.g., 0.2), use percentile-based labeling instead of fixed threshold |
| `--normalize` | False | Z-score normalize feature columns before windowing |

### Multi-region training arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--dataset_names` | None | Comma-separated dataset names for multi-region training (e.g., `italy,switzerland,japan`) |
| `--dataset_paths` | None | Comma-separated dataset paths matching `--dataset_names` |

### Cross-test CLI arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--cross_test` | None | Dataset name to cross-test on (e.g., `switzerland`, `japan`, `austria`) |
| `--cross_test_path` | ./datasets/comcat/tests/ | Base path for cross-test CSVs |
| `--cross_test_bin_size` | None | Falls back to `--bin_size_days` if not set |
| `--cross_test_mag_threshold` | None | Falls back to `--mag_threshold` if not set |
| `--cross_test_anomaly_rate` | None | Falls back to `--anomaly_rate` if not set |

### Example usage

```bash
# Train on Italy with fixed threshold, cross-test on Switzerland
python main.py \
  --dataset_path ./datasets/comcat/ --dataset_name italy \
  --cross_test switzerland --cross_test_path ./datasets/comcat/tests/ \
  --model ChronosLSTM --context 5 --num_epochs 100 --bin_size_days 30 --mag_threshold 4.0

# Train on Italy with percentile labeling (20% anomalies), cross-test on Austria
python main.py \
  --dataset_path ./datasets/comcat/ --dataset_name italy \
  --cross_test austria --cross_test_path ./datasets/comcat/tests/ \
  --model ChronosLSTM --context 5 --num_epochs 100 \
  --bin_size_days 30 --anomaly_rate 0.2 --cross_test_anomaly_rate 0.2

# Multi-region training: Italy + Switzerland + Japan, cross-test on Austria
python main.py \
  --dataset_names italy,switzerland,japan \
  --dataset_paths ./datasets/comcat/,./datasets/comcat/tests/switzerland/,./datasets/comcat/tests/ \
  --cross_test austria --cross_test_path ./datasets/comcat/tests/ \
  --model ChronosLSTM --context 5 --num_epochs 100 \
  --bin_size_days 30 --anomaly_rate 0.2 --cross_test_anomaly_rate 0.2 \
  --normalize
```

### Context recommendation for ComCat

The Swiss ComCat catalog (2000–2026) has ~701 events, only ~19 with mag > 4. With 90-day bins there are ~105 bins total. Use a **small context** (e.g., 10–20 bins ≈ 900–1800 days per window) so:
- You get enough training windows.
- Magnitude > 3 events appear inside multiple windows, giving the classifier positive samples to learn from.

## Adding another dataset (template)

1. Create `datasets/<name>/` and place raw files there.
2. Create `utils/<name>_utils.py` following the contract above (see `cwru_utilities.py` or `landingGear_utils.py` for examples).
3. Import + `elif` branch in `main.py`.
4. Run `python main.py --dataset_path ./datasets/<name>/ --dataset_name <name> ...`.

## Notes

- The minimum Python version is 3.11.
- Install Chronos forecasting: `pip install git+https://github.com/amazon-science/chronos-forecasting.git`
- Install deps: `pip install -r requirements.txt`
- Wandb logging is enabled by default; pass `--use_wandb` to enable, otherwise it runs in disabled mode.
- The `--dataset_path` flag is required (omitted in some README examples by mistake).
