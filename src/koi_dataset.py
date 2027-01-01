import os
import requests
import pandas as pd
from io import StringIO

# NASA Exoplanet Archive TAP service
BASE_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

# Reproducible dataset configuration
SAMPLE_SIZE = 1000
RANDOM_STATE = 42

def download_koi_catalogue():

    print("\nConnecting to NASA Exoplanet Archive...")

    query = """
    SELECT
        kepid,
        kepoi_name,
        koi_disposition,
        koi_period,
        koi_time0bk,
        koi_duration,
        koi_depth,
        koi_prad
    FROM q1_q17_dr25_koi
    WHERE koi_disposition IN ('CONFIRMED', 'FALSE POSITIVE')
    """

    response = requests.get(
        BASE_URL,
        params={
            "query": query,
            "format": "csv"
        },
        timeout=120
    )

    response.raise_for_status()

    df = pd.read_csv(StringIO(response.text))

    print("Catalogue downloaded successfully!")
    print("Total records:", len(df))

    return df


def prepare_dataset(df):

    print("\nPreparing dataset...")

    required_columns = [
        "kepid",
        "kepoi_name",
        "koi_disposition",
        "koi_period",
        "koi_time0bk",
        "koi_duration",
        "koi_depth",
        "koi_prad"
    ]

    df = df[required_columns].copy()

    df = df.dropna(
        subset=[
            "kepid",
            "kepoi_name",
            "koi_period",
            "koi_time0bk"
        ]
    )

    # Keep only confirmed planets and false positives
    confirmed = df[
        df["koi_disposition"] == "CONFIRMED"
    ]

    false_positives = df[
        df["koi_disposition"] == "FALSE POSITIVE"
    ]

    print("Confirmed planets:", len(confirmed))
    print("False positives:", len(false_positives))

    if len(confirmed) < SAMPLE_SIZE:
        raise ValueError("Not enough confirmed planets.")

    if len(false_positives) < SAMPLE_SIZE:
        raise ValueError("Not enough false positives.")

    # Select a balanced sample
    confirmed_sample = confirmed.sample(
        n=SAMPLE_SIZE,
        random_state=RANDOM_STATE
    )

    false_positive_sample = false_positives.sample(
        n=SAMPLE_SIZE,
        random_state=RANDOM_STATE
    )

    dataset = pd.concat(
        [confirmed_sample, false_positive_sample]
    )

    # Binary classification labels
    dataset["label"] = dataset[
        "koi_disposition"
    ].map({
        "CONFIRMED": 1,
        "FALSE POSITIVE": 0
    })

    dataset = dataset.sample(
        frac=1,
        random_state=RANDOM_STATE
    ).reset_index(drop=True)

    return dataset


def main():

    os.makedirs("data/raw", exist_ok=True)

    os.makedirs("data/processed", exist_ok=True)

    catalogue = download_koi_catalogue()

    catalogue.to_csv(
        "data/raw/koi_catalogue.csv",
        index=False
    )

    dataset = prepare_dataset(catalogue)

    output_path = "data/processed/koi_dataset.csv"

    dataset.to_csv(
        output_path,
        index=False
    )

    print("\n========== DATASET SUMMARY ==========")

    print("Total selected objects:", len(dataset))

    print("\nClass distribution:")

    print(dataset["koi_disposition"].value_counts())

    print("\nDataset saved to:", output_path)

    print("\nExoFinder AI dataset preparation complete!")


if __name__ == "__main__":
    main()
