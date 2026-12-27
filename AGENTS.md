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
   elif args.dataset_name.lower() == 'comcat':
       dataGenerator = comcat_dataset_generator(args.dataset_path, args.context)
   ```
3. The dataset folder (`datasets/comcat/`) is passed via `--dataset_path`.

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

## ComCat earthquake dataset (planned)

**File**: `utils/comcat_utils.py`
**Function**: `comcat_dataset_generator(path, context, bin_size_days=90, mag_threshold=3.0)`
**Dataset name**: `'comcat'`
**Folder**: `datasets/comcat/`

Processing steps:
1. Load a USGS ComCat CSV (columns: `time`, `depth`, `mag`, etc.).
2. Convert `time` (ISO 8601) to days since first event.
3. Bin into `bin_size_days` intervals (default **90 days**).
4. Compute per-bin features: `event_count`, `max_magnitude`, `mean_magnitude`, `mean_depth`, `log_moment` (log10 seismic moment).
5. Label `class = 1` if `max_magnitude > mag_threshold` in the bin (default **3.0**), else `0`.
6. Apply `create_windowed_dataframe(df, context)` and yield `(fileName, df)`.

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
