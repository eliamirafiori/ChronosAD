# CHRONOSAD FOR EARTHQUAKE FORECASTING

Author: Elia Mirafiori

Registration Number: VR537643

Email: <elia.mirafiori@studenti.univr.it>

## INTRODUCTION

The goal of this project is to understand if a Forecasting Model developed for Anomaly Detection can be used in a different field such as Earthquake Forecasting. The idea basically tries to map the Earthquale Forecasting problem as an Anomaly in the Earth's movements.

## CHRONOSAD

The Forecasting model selected is ChronosAD, it has been developed by researchers from the University of Verona, University of Austria, ETH Zurich, and Reykjavik University.

It employs a two-stage pipeline: first, it uses Chronos, a foundation model developed by Amazon, to extract embeddings for each time series in a zero-shot manner. Then, a custom-developed Temporal Block, composed of Bidirectional Long Short-Term Memory (BiLSTM) and Multi-Head Attention, refines these embeddings to capture temporal dependencies and highlight salient patterns.

## HYPOTHESIS

The hypothesis states that if a Earthquake Forecasting is framed as Anomaly Detection problem, then a Forecasting Model for Anomaly Detection such as ChronosAD can be used to forecast a Earthquake given enough data to train the model on.

## DATASET

The dataset used has been ComCat on four different regions: Italy, Switzerland, Japan, and Austria.

These regions have been chosen for their diversity in data, seismic movement, earthquakes' magnitudes, and earthquakes' frequency.

## IMPLEMENTATION

To used the ComCat data to train and test ChronosAD, it was necessary to implement some utils to load the data from CSVs file and let the model ingest it flawlessly.

### TIME BINS

Aggregate raw earthquake events into regular time intervals (e.g., 30 days = 1 bin). Each bin computes features: `event_count`, `max_magnitude`, `mean_magnitude`, `mean_depth`, `log_moment`.

Raw earthquake data is irregular, some days have 10 events, some have zero. Chronos needs evenly-spaced time series input. Binning converts irregular event data into regular rows.

Without binning, it's not possible to feed earthquake data into ChronosLSTM. Binning creates one row per fixed time interval with aggregated features.

### CONTEXT

The number of consecutive time bins packed into a single training sample/window. `context=5` with `bin_size_days=30` means each sample spans 150 days.

### PERCENTILA-BASED LABELING (`--anomaly_rate`)

Instead of `max_magnitude > threshold (fixed)`, labels the top `X%` most active bins in each catalog as anomalies.

Percentile labeling made cross-region transfer good because every region has the same anomaly definition: "unusually active for this region."

### Z-SCORE NORMALIZATION (`--normalize`)

Centers and scales each feature column to zero mean and unit variance before windowing.

When combined with multi-region training, it hurt performance:

- Multi-region + normalize -> Austria AUC: 0.438 (worse than random)

Normalization removes regional scale differences. Japan's high seismicity and Austria's low seismicity both get centered to zero mean, so the model can't learn what's "normal" for each region. All regions look statistically identical after normalization.

### MULTI-REGION TRAINING (`--dataset_names` / `--dataset_paths`)

Train on Italy + Switzerland + Japan combined, then test on Austria.

### CROSS-TESTING (`--cross_test`)

Train on one dataset, save model weights, then evaluate on a completely different region's data (held-out, no train/test split).

This tells whether the model learns region-invariant earthquake patterns or just overfits to one catalog.

## TRAINING

## TESTING

## RESULTS

## FUTURE WORKS
