import pandas as pd
from pathlib import Path
from features import build_features

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)


def load_v0():
    df = pd.read_csv(RAW / "machines_v0.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.rename(columns={"temperature_c": "temperature_c"})
    return df[["timestamp", "machine_id", "temperature_c", "vibration_mm_s", "rpm"]]


def load_v1():
    df = pd.read_csv(RAW / "machines_v1.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["temperature_c"] = (df["temperature_f"] - 32) * 5 / 9
    return df[["timestamp", "machine_id", "temperature_c", "vibration_mm_s", "rpm"]]


def main():
    v0 = load_v0()
    v1 = load_v1()

    # Iteration 1: v0 only
    v0 = v0.drop_duplicates(["machine_id", "timestamp"])
    iter1 = build_features(v0)
    iter1.to_csv(OUT / "iteration1.csv", index=False)

    # Iteration 2: combined data, prefer v1 in overlapping records
    combined = pd.concat([v0, v1], ignore_index=True)
    combined = combined.drop_duplicates(
        ["machine_id", "timestamp"], keep="last"
    )
    combined = combined.sort_values(["machine_id", "timestamp"])

    iter2 = build_features(combined)
    iter2.to_csv(OUT / "iteration2_all.csv", index=False)

    # Latest 20% of unique timestamps for chronological test split
    unique_times = sorted(iter2["timestamp"].unique())
    split_index = int(len(unique_times) * 0.8)
    cutoff = unique_times[split_index]

    # Purge the 10-minute target horizon before the test cutoff
    purge_start = cutoff - pd.Timedelta(minutes=10)

    train = iter2[iter2["timestamp"] < purge_start].copy()
    test = iter2[iter2["timestamp"] >= cutoff].copy()

    train.to_csv(OUT / "train.csv", index=False)
    test.to_csv(OUT / "test.csv", index=False)

    print("Iteration 1 rows:", len(iter1))
    print("Iteration 2 rows:", len(iter2))
    print("Train rows:", len(train))
    print("Test rows:", len(test))
    print("Test cutoff:", cutoff)


if __name__ == "__main__":
    main()
