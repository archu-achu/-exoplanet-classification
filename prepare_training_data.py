
import os
import numpy as np
import pandas as pd
import lightkurve as lk

from sklearn.model_selection import train_test_split

from preprocessing import (
    normalize_light_curve,
    extract_flux,
    prepare_input
)

DATASET_PATH = "data/processed/koi_dataset.csv"

OUTPUT_DIR = "data/processed"

SAMPLE_SIZE = 30

INPUT_SIZE = 200


def download_and_process(kepid, period, epoch):

    try:
        search_result = lk.search_lightcurve(
            f"KIC {int(kepid)}",
            mission="Kepler"
        )

        if len(search_result) == 0:
            return None

        lc_collection = search_result.download_all()

        if lc_collection is None:
            return None

        lc = lc_collection.stitch()

        lc = normalize_light_curve(lc)
        folded = lc.fold(
            period=period,
            epoch_time=epoch
        )

        flux = extract_flux(folded)

        processed = prepare_input(
            flux,
            size=INPUT_SIZE
        )

        if not np.all(np.isfinite(processed)):
            return None

        return processed

    except Exception as e:

        print(f"Failed for KIC {kepid}: {e}")

        return None


def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(DATASET_PATH)

    df = df.sample(
        n=min(SAMPLE_SIZE, len(df)),
        random_state=42
    )

    X = []
    y = []
    kepids = []

    for _, row in df.iterrows():

        print(f"Processing KIC {row['kepid']}")

        flux = download_and_process(
            row["kepid"],
            row["koi_period"],
            row["koi_time0bk"]
        )

        if flux is None:
            continue

        X.append(flux)
        y.append(row["label"])
        kepids.append(row["kepid"])

    X = np.array(X, dtype=np.float32)

    y = np.array(y, dtype=np.int32)

    print("\n========== TRAINING DATA SUMMARY ==========")

    print("Successful light curves:", len(X))

    print("Feature shape:", X.shape)

    print("Labels:", y.shape)

    if len(X) < 20:
        print("Not enough successful light curves.")
        return

    X = X.reshape(-1, INPUT_SIZE, 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    np.savez_compressed(
        os.path.join(OUTPUT_DIR, "training_data.npz"),
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test
    )

    print("\nTraining data saved successfully!")

    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)


if __name__ == "__main__":
    main()

