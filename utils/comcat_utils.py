import glob
import os

import numpy as np
import pandas as pd

from utils.utils import create_windowed_dataframe


def load_comcat_catalog(filepath: str) -> pd.DataFrame:
    """Load a USGS ComCat catalog CSV.

    Returns a DataFrame with columns ``time_days`` (float, days since first
    event), ``depth``, and ``mag``. The ``time`` column (ISO 8601) is parsed
    and converted to days relative to the earliest event.
    """
    df = pd.read_csv(filepath)
    if df.empty:
        return pd.DataFrame(columns=["time_days", "depth", "mag"])

    if "time" not in df.columns:
        raise ValueError(f"ComCat catalog {filepath} has no 'time' column.")

    time = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).copy()
    time = pd.to_datetime(df["time"], utc=True, errors="coerce")

    t0 = time.min()
    time_days = ((time - t0).dt.total_seconds() / 86400.0).to_numpy(dtype=float)

    depth = pd.to_numeric(df["depth"], errors="coerce").to_numpy(dtype=float) \
        if "depth" in df.columns else np.full(len(time_days), np.nan)
    mag = pd.to_numeric(df["mag"], errors="coerce").to_numpy(dtype=float) \
        if "mag" in df.columns else np.full(len(time_days), np.nan)

    catalog = pd.DataFrame({
        "time_days": time_days,
        "depth": depth,
        "mag": mag,
    }).sort_values("time_days").reset_index(drop=True)
    return catalog


def catalog_to_bins(catalog: pd.DataFrame, bin_size_days: float = 90.0,
                    mag_threshold: float = 3.0,
                    anomaly_rate: float = None) -> pd.DataFrame:
    """Aggregate a catalog into regular time bins and label anomalies.

    Each row is one time bin of length ``bin_size_days`` with features:
    ``event_count``, ``max_magnitude``, ``mean_magnitude``, ``mean_depth``,
    ``log_moment``.

    Labeling modes:

    * **Fixed threshold** (default): ``class = 1`` if ``max_magnitude >
      mag_threshold`` in the bin, else ``0``.
    * **Percentile-based** (when ``anomaly_rate`` is set): the top
      ``anomaly_rate`` fraction of bins by ``max_magnitude`` are labeled
      anomaly (class = 1), the rest normal (class = 0). This guarantees both
      classes exist regardless of regional seismicity rates.

    Bins with no events are always treated as normal (class = 0).
    """
    feature_columns = ["event_count", "max_magnitude", "mean_magnitude",
                       "mean_depth", "log_moment"]

    if catalog is None or catalog.empty:
        return pd.DataFrame({c: [] for c in feature_columns + ["class"]})

    t_max = float(catalog["time_days"].max())
    n_bins = max(1, int(np.ceil(t_max / bin_size_days)))
    edges = np.linspace(0.0, n_bins * bin_size_days, n_bins + 1)

    counts = np.zeros(n_bins, dtype=float)
    max_mag = np.full(n_bins, np.nan, dtype=float)
    mean_mag = np.full(n_bins, np.nan, dtype=float)
    mean_depth = np.full(n_bins, np.nan, dtype=float)
    log_moment = np.zeros(n_bins, dtype=float)

    mags = catalog["mag"].to_numpy(dtype=float)
    mags = np.where(np.isnan(mags), 0.0, mags)
    depths = catalog["depth"].to_numpy(dtype=float)
    depths = np.where(np.isnan(depths), 10.0, depths)
    moments = 10.0 ** (1.5 * mags + 9.1)

    bin_idx = np.digitize(catalog["time_days"].to_numpy(dtype=float), edges) - 1
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)

    for b in range(n_bins):
        mask = bin_idx == b
        if not mask.any():
            continue
        counts[b] = mask.sum()
        max_mag[b] = mags[mask].max()
        mean_mag[b] = mags[mask].mean()
        mean_depth[b] = depths[mask].mean()
        log_moment[b] = np.log10(1.0 + float(moments[mask].sum()))

    # --- Labeling ---
    labels = np.zeros(n_bins, dtype=int)
    valid_bins = ~np.isnan(max_mag)  # bins with at least one event

    if anomaly_rate is not None and anomaly_rate > 0:
        # Percentile-based: label top anomaly_rate fraction of valid bins as anomalies.
        n_anomaly = max(1, int(round(anomaly_rate * valid_bins.sum())))
        n_anomaly = min(n_anomaly, valid_bins.sum() - 1)  # keep at least one normal
        valid_indices = np.where(valid_bins)[0]
        # Sort valid bins by max_magnitude descending, pick top n_anomaly.
        order = np.argsort(max_mag[valid_indices], kind="mergesort")[::-1]
        anomaly_indices = valid_indices[order[:n_anomaly]]
        labels[anomaly_indices] = 1
    else:
        # Fixed threshold.
        labels[(max_mag > mag_threshold) & valid_bins] = 1

    df = pd.DataFrame({
        "event_count": counts,
        "max_magnitude": max_mag,
        "mean_magnitude": mean_mag,
        "mean_depth": mean_depth,
        "log_moment": log_moment,
        "class": labels,
    })
    return df


def zscore_normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Z-score normalize feature columns (exclude ``class``).

    Each feature column is centered to zero mean and unit variance using
    statistics computed from the dataframe itself. Columns with zero variance
    are left unchanged (avoid division by zero).
    """
    feature_columns = [c for c in df.columns if c != "class"]
    result = df.copy()
    for col in feature_columns:
        values = result[col].values
        mu = float(np.mean(values))
        sigma = float(np.std(values))
        if sigma > 1e-12:
            result[col] = (values - mu) / sigma
        else:
            result[col] = values - mu  # center only
    return result


def comcat_dataset_generator(path: str, context: int,
                             bin_size_days: float = 90.0,
                             mag_threshold: float = 3.0,
                             anomaly_rate: float = None,
                             normalize: bool = False):
    """Generate windowed ComCat earthquake dataframes.

    Follows the repo convention: yields ``(file_name, dataframe)`` pairs where
    each dataframe has feature columns plus a ``class`` column (0 = normal,
    1 = anomaly) and rows are fixed-size windows of ``context`` time bins.

    Parameters
    ----------
    path : str
        Folder containing ComCat catalog CSV(s).
    context : int
        Number of time bins per window.
    bin_size_days : float, default 90.0
        Length of each time bin in days.
    mag_threshold : float, default 3.0
        Magnitude above which a bin is labeled as anomaly (class = 1).
        Ignored if ``anomaly_rate`` is set.
    anomaly_rate : float, optional
        If set (e.g., 0.2), the top ``anomaly_rate`` fraction of bins by
        ``max_magnitude`` in each catalog are labeled as anomalies, regardless
        of magnitude. This guarantees both classes exist and makes anomaly
        rates comparable across regions with different seismicity.
    normalize : bool, default False
        If True, z-score normalize feature columns before windowing.
    """
    print("Loading ComCat the dataset [...]")

    os.makedirs(path, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(path, "*.csv")))

    if not csv_files:
        print(f"No catalog CSV found in {path}.")
        return

    for filepath in csv_files:
        file_name = os.path.splitext(os.path.basename(filepath))[0]

        catalog = load_comcat_catalog(filepath)
        binned = catalog_to_bins(catalog,
                                 bin_size_days=bin_size_days,
                                 mag_threshold=mag_threshold,
                                 anomaly_rate=anomaly_rate)

        if normalize:
            binned = zscore_normalize(binned)

        binned = create_windowed_dataframe(binned, context)
        binned = binned.reset_index(drop=True)

        if binned.empty:
            print(f"Skipping {file_name}: not enough bins for one window of "
                  f"context={context}.")
            continue

        yield (file_name, binned)
