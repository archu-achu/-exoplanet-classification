import os
import sys
import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix
)

sys.path.append(
    os.path.dirname(os.path.abspath(__file__))
)

from baseline_model import build_baseline_model


DATA_PATH = "data/processed/training_data.npz"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)


def main():

    # Load dataset
    print("Loading training dataset...")

    data = np.load(DATA_PATH)

    X_train = data["X_train"]
    X_test = data["X_test"]

    y_train = data["y_train"]
    y_test = data["y_test"]

    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    # Build CNN model
    print("\nBuilding CNN model...")

    model = build_baseline_model()

    model.summary()

    # Train CNN
    print("\nStarting CNN training...")

    history = model.fit(
        X_train,
        y_train,
        epochs=30,
        batch_size=8,
        validation_split=0.2,
        verbose=1
    )

    # Evaluate model
    print("\nEvaluating model...")

    loss, accuracy = model.evaluate(
        X_test,
        y_test,
        verbose=0
    )

    predictions = model.predict(
        X_test,
        verbose=0
    ).flatten()

    predicted_labels = (
        predictions >= 0.5
    ).astype(int)

    # Display results
    print("\n========== RESULTS ==========")

    print("Test Loss:", loss)
    print("Test Accuracy:", accuracy)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predicted_labels,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(
        confusion_matrix(
            y_test,
            predicted_labels
        )
    )

    # Save trained model
    print("\nSaving trained CNN model...")

    model_path = os.path.join(
        MODEL_DIR,
        "exofinder_cnn.keras"
    )

    print("Number of model weights:", len(model.weights))

    if len(model.weights) == 0:
        raise RuntimeError(
            "CNN model has no trained weights!"
        )

    model.save(model_path)

    print("Model saved successfully!")

    # Verify model file
    if not os.path.exists(model_path):
        raise RuntimeError(
            "Model file was not created!"
        )

    print("\nModel file verified:", model_path)

    # Test model loading
    print("\nTesting model loading...")

    loaded_model = tf.keras.models.load_model(
        model_path
    )

    print("Model loaded successfully!")

    print("Input shape:", loaded_model.input_shape)
    print("Output shape:", loaded_model.output_shape)

    print("\nCNN training and saving completed successfully!")


if __name__ == "__main__":
    main()
