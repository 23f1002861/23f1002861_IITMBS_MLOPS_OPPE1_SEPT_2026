import pandas as pd
import numpy as np

FEATURE_COLUMNS = ["temp_mean_15", "vib_std_5", "rpm_change_10"]


def build_features(raw):
    """
    Build time-aware features and the target for each machine.

    Features:
      temp_mean_15: mean temperature over (t-15min, t]
      vib_std_5: sample std over (t-5min, t], minimum 2 readings
      rpm_change_10: current RPM minus RPM at exact t-10min
      overheat_10: temperature at exact t+10min >= 90 C
    """
    df = raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["machine_id", "timestamp"])

    results = []

    for machine_id, g in df.groupby("machine_id"):
        g = g.sort_values("timestamp").copy()
        g = g.set_index("timestamp")

        # Rolling windows: (t-window, t]
        g["temp_mean_15"] = g["temperature_c"].rolling(
            "15min", closed="right"
        ).mean()

        g["vib_std_5"] = g["vibration_mm_s"].rolling(
            "5min", closed="right", min_periods=2
        ).std()

        # Exact timestamp t-10 minutes
        rpm_10_ago = g["rpm"].reindex(
            g.index - pd.Timedelta(minutes=10)
        ).to_numpy()

        g["rpm_change_10"] = g["rpm"].to_numpy() - rpm_10_ago

        # Target from exact timestamp t+10 minutes
        future_temp = g["temperature_c"].reindex(
            g.index + pd.Timedelta(minutes=10)
        ).to_numpy()

        g["overheat_10"] = (future_temp >= 90.0).astype(float)
        g.loc[pd.isna(future_temp), "overheat_10"] = np.nan

        g["machine_id"] = machine_id
        g = g.reset_index()

        results.append(g)

    features = pd.concat(results, ignore_index=True)

    # Remove rows with missing features or target
    features = features.dropna(
        subset=FEATURE_COLUMNS + ["overheat_10"]
    )

    features["overheat_10"] = features["overheat_10"].astype(int)

    return features
