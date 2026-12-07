
import pandas as pd

from src.split_data import split_data
from src.transform_data import create_features


# Prepare feature data without incomplete feature rows
def prepare_data(sample_data, feature_config):

    df = create_features(
        sample_data,
        feature_config,
    )

    feature_columns = (
        [f"ret_{w}" for w in feature_config["return_windows"]]
        + [f"vol_{w}" for w in feature_config["volatility_windows"]]
        + [f"sma_ratio_{w}" for w in feature_config["sma_windows"]]
    )

    return df.dropna(
        subset=feature_columns
    ).reset_index(drop=True)


# Verify that all three datasets are created
def test_split_outputs(
    sample_data,
    feature_config,
    split_config,
):

    df = prepare_data(sample_data, feature_config)

    train, test, inference = split_data(
        df,
        split_config,
    )

    assert not train.empty
    assert not test.empty
    assert not inference.empty


# Verify the configured train and test sizes
def test_split_sizes(
    sample_data,
    feature_config,
    split_config,
):

    df = prepare_data(sample_data, feature_config)

    train, test, inference = split_data(
        df,
        split_config,
    )

    n_labelled = df["target"].notna().sum()

    split_index = int(
        n_labelled * (1 - split_config["test_size"])
    )

    expected_train = split_index - split_config["gap"]
    expected_test = n_labelled - split_index

    assert len(train) == expected_train
    assert len(test) == expected_test
    assert len(inference) == 1


# Verify that training observations precede test observations
def test_chronological_split(
    sample_data,
    feature_config,
    split_config,
):

    df = prepare_data(sample_data, feature_config)

    train, test, inference = split_data(
        df,
        split_config,
    )

    assert train["date"].max() < test["date"].min()
    assert test["date"].max() < inference["date"].min()


# Verify that datasets do not share observations
def test_no_dataset_overlap(
    sample_data,
    feature_config,
    split_config,
):

    df = prepare_data(sample_data, feature_config)

    train, test, inference = split_data(
        df,
        split_config,
    )

    train_dates = set(train["date"])
    test_dates = set(test["date"])
    inference_dates = set(inference["date"])

    assert train_dates.isdisjoint(test_dates)
    assert train_dates.isdisjoint(inference_dates)
    assert test_dates.isdisjoint(inference_dates)


# Verify that the temporal gap is respected
def test_temporal_gap(
    sample_data,
    feature_config,
    split_config,
):

    df = prepare_data(sample_data, feature_config)

    train, test, _ = split_data(
        df,
        split_config,
    )

    gap_rows = df[
        (df["date"] > train["date"].max())
        & (df["date"] < test["date"].min())
    ]

    assert len(gap_rows) == split_config["gap"]


# Verify that training labels do not reach the test period
def test_no_target_leakage(
    sample_data,
    feature_config,
    split_config,
):

    df = prepare_data(sample_data, feature_config)

    train, test, _ = split_data(
        df,
        split_config,
    )

    last_train_position = df.index[
        df["date"] == train["date"].max()
    ][0]

    horizon = feature_config["forecast_horizon"]

    last_target_date = df["date"].iloc[
        last_train_position + horizon
    ]

    assert last_target_date < test["date"].min()


# Verify that training and test targets are available
def test_labelled_datasets(
    sample_data,
    feature_config,
    split_config,
):

    df = prepare_data(sample_data, feature_config)

    train, test, _ = split_data(
        df,
        split_config,
    )

    assert train["target"].notna().all()
    assert test["target"].notna().all()


# Verify that inference observations have unknown targets
def test_inference_target(
    sample_data,
    feature_config,
    split_config,
):

    df = prepare_data(sample_data, feature_config)

    _, _, inference = split_data(
        df,
        split_config,
    )

    assert inference["target"].isna().all()


# Verify that inference contains the latest observation
def test_latest_inference_observation(
    sample_data,
    feature_config,
    split_config,
):

    df = prepare_data(sample_data, feature_config)

    _, _, inference = split_data(
        df,
        split_config,
    )

    assert inference["date"].max() == df["date"].max()


# Verify that unsorted input is handled correctly
def test_unsorted_input(
    sample_data,
    feature_config,
    split_config,
):

    df = prepare_data(sample_data, feature_config)

    shuffled = df.sample(
        frac=1,
        random_state=42,
    )

    train, test, inference = split_data(
        shuffled,
        split_config,
    )

    assert train["date"].is_monotonic_increasing
    assert test["date"].is_monotonic_increasing
    assert inference["date"].is_monotonic_increasing
