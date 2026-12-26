
import numpy as np
import pandas as pd
import pytest

from src.validate_data import validate_data
from src.transform_data import create_features
from src.split_data import split_data
from src.train import get_feature_columns


# Execute the connected data preparation components
@pytest.fixture
def prepared_datasets(
    sample_data,
    validation_config,
    feature_config,
    split_config,
):

    errors = validate_data(
        sample_data,
        validation_config,
        "BBUS",
    )

    assert not errors

    df = create_features(
        sample_data,
        feature_config,
    )

    features = get_feature_columns(feature_config)

    df = df.dropna(
        subset=features
    ).reset_index(drop=True)

    return split_data(df, split_config)


# Verify successful interaction between pipeline components
def test_complete_data_pipeline(prepared_datasets):

    train, test, inference = prepared_datasets

    assert not train.empty
    assert not test.empty
    assert not inference.empty

    assert train["date"].max() < test["date"].min()
    assert test["date"].max() < inference["date"].min()


# Verify consistent feature schemas across datasets
def test_feature_schema_consistency(
    prepared_datasets,
    feature_config,
):

    train, test, inference = prepared_datasets

    features = get_feature_columns(feature_config)

    for dataset in [train, test, inference]:

        assert all(
            feature in dataset.columns
            for feature in features
        )

        assert np.isfinite(
            dataset[features].to_numpy()
        ).all()

    assert list(train.columns) == list(test.columns)
    assert list(train.columns) == list(inference.columns)


# Verify preservation of the latest inference observation
def test_inference_data_preservation(
    prepared_datasets,
    sample_data,
):

    train, test, inference = prepared_datasets

    assert train["target"].notna().all()
    assert test["target"].notna().all()
    assert inference["target"].isna().all()

    assert inference["date"].max() == (
        sample_data["date"].max()
    )


# Verify dataset compatibility with Parquet storage
def test_parquet_roundtrip(
    prepared_datasets,
    tmp_path,
):

    train, test, inference = prepared_datasets

    datasets = {
        "train": train,
        "test": test,
        "inference": inference,
    }

    for name, dataset in datasets.items():

        path = tmp_path / f"{name}.parquet"

        dataset.to_parquet(path, index=False)

        loaded = pd.read_parquet(path)

        pd.testing.assert_frame_equal(
            dataset.reset_index(drop=True),
            loaded.reset_index(drop=True),
        )
