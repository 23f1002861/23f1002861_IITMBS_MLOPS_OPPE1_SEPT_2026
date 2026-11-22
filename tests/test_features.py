import pandas as pd
from src.features import build_features


def test_feature_columns():
    data = pd.DataFrame({
        "machine_id": ["M01"] * 4,
        "timestamp": pd.to_datetime([
            "2026-01-01 00:00:00",
            "2026-01-01 00:05:00",
            "2026-01-01 00:10:00",
            "2026-01-01 00:15:00",
        ]),
        "temperature_c": [70, 75, 80, 95],
        "vibration_mm_s": [1.0, 1.2, 1.1, 1.5],
        "rpm": [1000, 1100, 1050, 1200],
    })

    result = build_features(data)

    expected = [
        "temp_mean_15",
        "vib_std_5",
        "rpm_change_10",
        "overheat_10",
        "machine_id",
    ]

    for column in expected:
        assert column in result.columns


def test_target_is_binary():
    data = pd.DataFrame({
        "machine_id": ["M01"] * 4,
        "timestamp": pd.to_datetime([
            "2026-01-01 00:00:00",
            "2026-01-01 00:05:00",
            "2026-01-01 00:10:00",
            "2026-01-01 00:15:00",
        ]),
        "temperature_c": [70, 75, 80, 95],
        "vibration_mm_s": [1.0, 1.2, 1.1, 1.5],
        "rpm": [1000, 1100, 1050, 1200],
    })

    result = build_features(data)

    assert set(result["overheat_10"].unique()).issubset({0, 1})
