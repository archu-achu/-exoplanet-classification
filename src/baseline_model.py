import tensorflow as tf

from tensorflow.keras import layers, models


def build_baseline_model():

    model = models.Sequential([

        layers.Input(shape=(200, 1)),

        # First convolution block
        layers.Conv1D(
            filters=32,
            kernel_size=5,
            activation="relu",
            padding="same"
        ),

        layers.BatchNormalization(),

        layers.MaxPooling1D(pool_size=2),

        # Second convolution block
        layers.Conv1D(
            filters=64,
            kernel_size=5,
            activation="relu",
            padding="same"
        ),

        layers.BatchNormalization(),

        layers.MaxPooling1D(pool_size=2),

        # Reduce parameters
        layers.GlobalAveragePooling1D(),

        # Fully connected layer
        layers.Dense(
            64,
            activation="relu"
        ),

        layers.Dropout(0.3),

        # Binary classification
        layers.Dense(
            1,
            activation="sigmoid"
        )

    ])

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=0.001
        ),

        loss="binary_crossentropy",

        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall")
        ]

    )

    return model


if __name__ == "__main__":

    model = build_baseline_model()

    model.summary()
