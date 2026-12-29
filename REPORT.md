# CHRONOSAD FOR EARTHQUAKE FORECASTING

Author: Elia Mirafiori

Registration Number: VR537643

Email: <elia.mirafiori@studenti.univr.it>

## INTRODUCTION

The goal of this project is to understand if a Forecasting Model developed for Anomaly Detection can be used in a different field such as Earthquake Forecasting. The idea basically tries to map the Earthquake Forecasting problem as an Anomaly in the Earth's movements.

## CHRONOSAD

The Forecasting model selected is ChronosAD, it has been developed by researchers from the University of Verona, University of Austria, ETH Zurich, and Reykjavik University.

It employs a two-stage pipeline: first, it uses Chronos, a foundation model developed by Amazon, to extract embeddings for each time series in a zero-shot manner. Then, a custom-developed Temporal Block, composed of Bidirectional Long Short-Term Memory (BiLSTM) and Multi-Head Attention, refines these embeddings to capture temporal dependencies and highlight salient patterns.

## HYPOTHESIS

The hypothesis states that if Earthquake Forecasting is framed as an Anomaly Detection problem, then a Forecasting Model for Anomaly Detection such as ChronosAD can be used to forecast earthquakes given enough data to train the model on.

## DATASET

The dataset used has been ComCat on four different regions: Italy, Switzerland, Japan, and Austria.

These regions have been chosen for their diversity in data, seismic movement, earthquakes' magnitudes, and earthquakes' frequency.

| Region      | Events  | Time Span | Seismicity |
| ----------- | ------- | --------- | ---------- |
| Italy       | ~701    | 2000–2026 | Medium     |
| Switzerland | ~701    | 2000–2026 | Low        |
| Japan       | ~20,000 | 2007–2026 | Very High  |
| Austria     | ~890    | 2000–2026 | Low        |

## IMPLEMENTATION

To use the ComCat data to train and test ChronosAD, it was necessary to implement some utils to load the data from CSV files and let the model ingest it flawlessly.

### `utils/comcat_utils.py`

Created a new dataset utility following the same convention as other `utils/*_utils.py` modules in the repository. It exposes `comcat_dataset_generator(path, context)` which yields `(fileName, dataframe)` pairs.

### TIME BINS

Aggregate raw earthquake events into regular time intervals (e.g., 30 days = 1 bin). Each bin computes features: `event_count`, `max_magnitude`, `mean_magnitude`, `mean_depth`, `log_moment`.

Raw earthquake data is irregular, some days have 10 events, some have zero. Chronos needs evenly-spaced time series input. Binning converts irregular event data into regular rows.

Without binning, it's not possible to feed earthquake data into ChronosLSTM. Binning creates one row per fixed time interval with aggregated features.

### CONTEXT

The number of consecutive time bins packed into a single training sample/window. `context=5` with `bin_size_days=30` means each sample spans 150 days.

Effect of context on dataset size:

| Context       | Bins per Window | Approx. Windows (Italy, 26 years) |
| ------------- | --------------- | --------------------------------- |
| 256 (default) | 7,680 days      | ~1 (not usable)                   |
| 10            | 300 days        | ~9                                |
| 5             | 150 days        | ~18                               |
| 2             | 60 days         | ~44                               |

**Recommendation:** Use small context (2–5) for earthquake data, since large context values yield too few samples for training.

### PERCENTILE-BASED LABELING (`--anomaly_rate`)

Instead of `max_magnitude > threshold (fixed)`, labels the top `X%` most active bins in each catalog as anomalies.

Percentile labeling made cross-region transfer good because every region has the same anomaly definition: "unusually active for this region."

| Labeling Mode               | Italy Anomaly Rate | Austria Anomaly Rate | Japan Anomaly Rate |
| --------------------------- | ------------------ | -------------------- | ------------------ |
| Fixed threshold (mag > 4.0) | High               | Very Low             | Very High          |
| Percentile (0.2)            | Exactly 20%        | Exactly 20%          | Exactly 20%        |

### Z-SCORE NORMALIZATION (`--normalize`)

Centers and scales each feature column to zero mean and unit variance before windowing.

When combined with multi-region training, it hurt performance:

- Multi-region + normalize → Austria AUC: 0.438 (worse than random)

Normalization removes regional scale differences. Japan's high seismicity and Austria's low seismicity both get centered to zero mean, so the model can't learn what's "normal" for each region. All regions look statistically identical after normalization.

**Verdict:** Not recommended for this use case.

### MULTI-REGION TRAINING (`--dataset_names` / `--dataset_paths`)

Train on Italy + Switzerland + Japan combined, then test on Austria.

**Result:** Multi-region training did not improve cross-region transfer.

| Training Set            | Test Set | Train AUC | Test AUC | Test AP |
| ----------------------- | -------- | --------- | -------- | ------- |
| Italy                   | Italy    | 1.0       | —        | —       |
| Italy                   | Austria  | 0.727     | 1.0      | 1.0     |
| Italy+Switzerland+Japan | Austria  | 0.945     | 0.438    | 0.027   |

Multi-region training performed worse than single-region training with percentile labeling. Japan's high seismicity (~20k events) dominated the training, and the model learned Japan-specific patterns that didn't transfer to Austria.

### CROSS-TESTING (`--cross_test`)

Train on one dataset, save model weights, then evaluate on a completely different region's data (held-out, no train/test split).

This tells whether the model learns region-invariant earthquake patterns or just overfits to one catalog.

| Train | Test               | Labeling         | Accuracy | AUC     | AP      |
| ----- | ------------------ | ---------------- | -------- | ------- | ------- |
| Italy | Italy (test split) | Fixed threshold  | 0.615    | 0.667   | 0.971   |
| Italy | Austria            | Fixed threshold  | 0.092    | 0.094   | 0.017   |
| Italy | Austria            | Percentile (0.2) | 0.985    | **1.0** | **1.0** |

## TRAINING

The model was trained using the ChronosLSTM architecture with the following hyperparameters:

| Parameter     | Value                                    |
| ------------- | ---------------------------------------- |
| Model         | ChronosLSTM                              |
| Context       | 5 (150 days per window with 30-day bins) |
| Batch Size    | 32                                       |
| Learning Rate | 0.001                                    |
| Epochs        | 100                                      |
| Optimizer     | Adam                                     |
| Loss Function | BCEWithLogitsLoss with pos_weight        |
| GPU           | Single GPU (gpu_idx=0)                   |

Training was performed on individual regions (Italy, Switzerland, Japan) and on combined multi-region datasets. The Chronos foundation model (`amazon/chronos-t5-large`) was used to embed each feature column's context window, producing embeddings cached locally to avoid re-computation.

Class imbalance was handled using `pos_weight` in `BCEWithLogitsLoss`, computed from the training set class distribution.

## TESTING

Testing was performed in two modes:

1. **Same-dataset testing:** 80/20 train/test split within the same region's catalog. The model is trained on 80% of windows and evaluated on the remaining 20%.

2. **Cross-region testing:** The model is trained on one region (e.g., Italy) and evaluated on a completely different region (e.g., Austria) with no data overlap. This measures generalization across geographic regions.

For cross-region testing, the trained model's `state_dict` is saved after training, then loaded into a fresh `ChronosLSTM` instance with the same number of input channels for evaluation on the target region's data.

## RESULTS

### Same-Dataset Results

| Region      | Labeling                    | Context | Accuracy | AUC | AP  |
| ----------- | --------------------------- | ------- | -------- | --- | --- |
| Italy       | Fixed threshold (mag > 4.0) | 5       | 0.923    | 1.0 | 1.0 |
| Italy       | Fixed threshold (mag > 4.0) | 2       | 0.909    | 1.0 | 1.0 |
| Switzerland | Fixed threshold (mag > 4.0) | 5       | ~0.9     | 1.0 | 1.0 |

### Cross-Region Results

| Train                   | Test        | Labeling                     | Accuracy  | AUC     | AP      |
| ----------------------- | ----------- | ---------------------------- | --------- | ------- | ------- |
| Italy                   | Switzerland | Fixed threshold              | 0.705     | 0.789   | 0.193   |
| Italy                   | Austria     | Fixed threshold              | 0.092     | 0.094   | 0.017   |
| Italy                   | Austria     | Percentile (0.2)             | **0.985** | **1.0** | **1.0** |
| Italy+Switzerland+Japan | Austria     | Percentile (0.2) + Normalize | 0.431     | 0.438   | 0.027   |

### Key Findings

1. **ChronosAD works on earthquake data:** Within-dataset AUC reaches 1.0, meaning the model can perfectly separate anomaly bins from normal bins within the same catalog.

2. **Percentile labeling enables cross-region transfer:** Fixed magnitude thresholds fail across regions due to different seismicity rates. Percentile labeling (top X% most active bins) achieves AUC=1.0 from Italy to Austria.

3. **Small context works best:** Context=5 (150-day windows) provides enough training samples while capturing relevant temporal patterns.

4. **Multi-region training is not helpful:** Combining regions with different seismicity rates degrades cross-region performance compared to single-region training with percentile labeling.

5. **Normalization is not helpful:** Z-score normalization removes regional scale differences that the model needs to distinguish normal from anomalous behavior.

## FUTURE WORKS

1. **Different model for earthquake-specific signals** — Explore alternative architectures that can ingest earthquake-specific input signals (e.g., seismic waveform data, ground motion parameters, focal mechanisms) in addition to the catalog-based features currently used.

2. **Shock and aftershock forecasting model** — Develop a model that does not simply classify anomalies but forecasts possible main shocks and aftershock sequences, predicting the timing, location, and magnitude of forthcoming seismic events.

3. **Feature engineering** — Explore additional features such as b-value (Gutenberg-Richter), inter-event time statistics, or spatial clustering metrics.

4. **Real-time forecasting** — Adapt the pipeline for online/incremental learning as new earthquake data arrives.

5. **Compare with traditional methods** — Benchmark ChronosAD against classical earthquake forecasting methods (ETAS, STEP, etc.) on the same ComCat catalogs.
