import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf

from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="ExoFinder AI",
    page_icon="🪐",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "exofinder_cnn.keras"

INPUT_LENGTH = 200


# ==========================================
# MODEL LOADING
# ==========================================

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None, "Model file not found."

    try:
        loaded_model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

        return loaded_model, None

    except Exception as error:

        return None, str(error)


model, model_error = load_model()


# ==========================================
# DASHBOARD HEADER
# ==========================================

st.title("🪐 ExoFinder AI")

st.subheader(
    "Explainable Deep Learning for Exoplanet Transit Vetting"
)

st.write(
    """
    Analyse Kepler transit signals using deep learning.

    This dashboard provides experimental CNN-based
    analysis of transit light curves.
    """
)

st.divider()


# ==========================================
# SIDEBAR
# ==========================================

st.sidebar.header("Signal Analysis")

period = st.sidebar.number_input(
    "Orbital Period (days)",
    min_value=0.1,
    max_value=10000.0,
    value=10.0,
    step=0.1
)

radius = st.sidebar.number_input(
    "Estimated Planet Radius (Earth radii)",
    min_value=0.1,
    max_value=100.0,
    value=1.5,
    step=0.1
)

st.sidebar.divider()

st.sidebar.caption(
    "ExoFinder AI | Experimental Research"
)


# ==========================================
# TRANSIT LIGHT CURVE
# ==========================================

st.header("📈 Transit Light Curve")

x = np.linspace(-0.5, 0.5, INPUT_LENGTH)

flux = np.ones(INPUT_LENGTH, dtype=np.float32)

# Synthetic transit signal

flux[95:105] = 0.99

fig, ax = plt.subplots(figsize=(10, 4))

ax.plot(
    x,
    flux,
    linewidth=2,
    label="Normalized Flux"
)

ax.set_xlabel("Orbital Phase")

ax.set_ylabel("Normalized Flux")

ax.set_title("Sample Exoplanet Transit Light Curve")

ax.grid(alpha=0.3)

ax.legend()

st.pyplot(fig)

plt.close(fig)

st.caption(
    "Note: This visualization uses a synthetic transit signal."
)

st.divider()


# ==========================================
# CNN CLASSIFICATION
# ==========================================

st.header("🧠 CNN Classification")


if model is None:

    st.error(
        "CNN model could not be loaded."
    )

    st.warning(
        f"Model location: {MODEL_PATH}"
    )

    if model_error:
        with st.expander("Technical error details"):
            st.code(model_error)

else:

    st.success(
        "Trained CNN model loaded successfully."
    )

    if st.button(
        "🚀 Analyse Signal",
        type="primary"
    ):

        try:

            # Prepare model input

            input_data = flux.reshape(
                1,
                INPUT_LENGTH,
                1
            )

            # Validate model input shape

            expected_shape = model.input_shape

            if isinstance(expected_shape, list):
                raise ValueError(
                    "This dashboard currently supports single-input CNN models only."
                )

            if (
                len(expected_shape) != 3
                or expected_shape[1] not in (None, INPUT_LENGTH)
                or expected_shape[2] not in (None, 1)
            ):
                raise ValueError(
                    f"Model expects input shape {expected_shape}, "
                    f"but dashboard provides {input_data.shape}."
                )

            # CNN prediction

            prediction_output = model.predict(
                input_data,
                verbose=0
            )

            prediction_output = np.asarray(
                prediction_output
            )

            if prediction_output.size != 1:
                raise ValueError(
                    "Expected a single CNN output value. "
                    f"Received shape: {prediction_output.shape}"
                )

            prediction = float(
                prediction_output.reshape(-1)[0]
            )

            if not np.isfinite(prediction):
                raise ValueError(
                    "CNN returned an invalid prediction."
                )

            # Display results

            st.subheader("Prediction Results")

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Orbital Period",
                    f"{period:.2f} days"
                )

            with col2:

                st.metric(
                    "Planet Radius",
                    f"{radius:.2f} Earth radii"
                )

            with col3:

                st.metric(
                    "CNN Output",
                    f"{prediction:.4f}"
                )

            # Display score only when it is probability-like

            if 0.0 <= prediction <= 1.0:

                st.progress(prediction)

                st.caption(
                    f"CNN output score: {prediction * 100:.2f}%"
                )

            else:

                st.warning(
                    "CNN output is outside the probability range. "
                    "It is displayed as a raw model score."
                )

            st.info(
                """
                This is an experimental CNN output generated
                from a synthetic sample light curve.

                The score should not be interpreted as a validated
                probability of an exoplanet detection.
                """
            )

        except Exception as error:

            st.error(
                "An error occurred during signal analysis."
            )

            st.exception(error)


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption(
    "ExoFinder AI | Kepler Transit Analysis | "
    "Experimental Deep Learning Research Project"
)
