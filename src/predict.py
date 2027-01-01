import os
import sys
import numpy as np
import tensorflow as tf

sys.path.append(
    os.path.dirname(os.path.abspath(__file__))
)

from preprocessing import (
    normalize_light_curve,
    fold_light_curve,
    extract_flux,
    prepare_input
)


# Model path
MODEL_PATH = "models/exofinder_cnn.keras"


def load_trained_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Trained CNN model not found!"
        )

    model = tf.keras.models.load_model(
        MODEL_PATH
    )

    print("CNN model loaded successfully!")

    return model


def predict_exoplanet(model, flux):

    # Prepare input
    processed = prepare_input(
        flux,
        size=200
    )

    # Reshape for CNN
    X = processed.reshape(
        1, 200, 1
    )

    # Predict probability
    probability = model.predict(
        X,
        verbose=0
    )[0][0]

    # Classification
    if probability >= 0.5:

        result = "Exoplanet Candidate"

    else:

        result = "Non-Exoplanet"

    return result, float(probability)


def main():

    print("\n========== EXOFINDER ==========")

    print("Loading trained CNN...")

    model = load_trained_model()

    # Sample test input
    print("\nGenerating sample light curve...")

    sample_flux = np.random.normal(
        1.0,
        0.01,
        200
    ).astype(np.float32)

    # Prediction
    result, probability = predict_exoplanet(
        model,
        sample_flux
    )

    print("\n========== PREDICTION ==========")

    print("Classification:", result)

    print(
        "Exoplanet Probability:",
        round(probability * 100, 2),
        "%"
    )

    print("\nPrediction completed!")


if __name__ == "__main__":

    main()
