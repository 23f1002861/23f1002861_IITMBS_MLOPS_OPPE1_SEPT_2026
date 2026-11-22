from datetime import timedelta

from feast import Entity, FeatureView, FeatureService, Field, FileSource
from feast.types import Float32, String

machine = Entity(
    name="machine",
    join_keys=["machine_id"],
)

machine_source = FileSource(
    name="machine_sensor_source",
    path="data/machine_features.parquet",
    timestamp_field="event_timestamp",
)

machine_sensor_features = FeatureView(
    name="machine_sensor_features",
    entities=[machine],
    ttl=timedelta(days=7),
    schema=[
        Field(name="temp_mean_15", dtype=Float32),
        Field(name="vib_std_5", dtype=Float32),
        Field(name="rpm_change_10", dtype=Float32),
    ],
    source=machine_source,
)

overheat_model_v1 = FeatureService(
    name="overheat_model_v1",
    features=[machine_sensor_features],
)
