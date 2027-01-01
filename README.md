ExoFinder AI

Multimodal Deep Learning for Exoplanet Detection and Transit Vetting

Overview

ExoFinder AI is a deep learning research project focused on identifying genuine exoplanets and distinguishing them from false positives using data from NASA’s Kepler Space Telescope.

The project investigates whether combining stellar light-curve information with pixel-level observations can improve exoplanet classification.

A Convolutional Neural Network (CNN) will be used to analyze transit signals, while a multimodal learning approach will incorporate additional pixel-level information. Explainable AI techniques will help interpret model predictions, and an interactive dashboard will visualize classification results.

Research Objectives

* Detect exoplanet transit signals using deep learning.
* Analyze global and local light-curve representations.
* Investigate the contribution of pixel-level information.
* Compare CNN baseline and multimodal model performance.
* Apply Explainable AI to interpret predictions.
* Develop an interactive dashboard for visualization.

Dataset

The project uses the Kepler Objects of Interest (KOI) catalogue from NASA’s Exoplanet Archive.

The target research dataset consists of 2,000 balanced signals, containing:

* Confirmed exoplanets.
* False positives.

Current Dataset Status

To test the data collection and preprocessing pipeline, an initial sample of 30 signals was selected from the larger dataset.

Processing all 2,000 light curves requires considerable time because the observations must be downloaded and processed individually.

Description	Samples
Target dataset	2,000
Initial processing sample	30
Full dataset processing	Pending

The initial 30 samples are used for pipeline testing before scaling up to the complete dataset.

Methodology

1. Data Collection

Collect Kepler Objects of Interest and their corresponding light curves using the Lightkurve library.

2. Data Preprocessing

* Flux normalization.
* Light-curve detrending.
* Phase folding using orbital period and transit epoch.
* Flux extraction.
* Fixed-size input preparation.

3. Dual Light-Curve Representation

Each light curve will have two complementary representations:

* Global View: Captures the full orbital phase.
* Local View: Focuses on the transit region.

4. CNN Baseline Model

A Convolutional Neural Network will analyze the global and local light-curve representations to classify exoplanet candidates and false positives.

5. Multimodal Learning

A second model will incorporate pixel-level information from Kepler observations to investigate whether additional spatial information improves classification performance.

6. Explainable AI

Explainability techniques will identify the important regions of the input signals that influence model predictions.

7. Interactive Dashboard

A dashboard will display:

* Processed light curves.
* Classification scores.
* Prediction results.
* Estimated planetary radius.
* Explainability visualizations.

Model Evaluation

The models will be evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC

To prevent data leakage, signals belonging to the same star will remain within a single dataset split.

Technology Stack

Technology	Purpose
Python	Programming
NumPy	Numerical computation
Pandas	Data processing
Lightkurve	Kepler data retrieval
Scikit-learn	Data splitting and evaluation
TensorFlow / Keras	CNN and deep learning
Matplotlib	Visualization
Streamlit	Interactive dashboard

Project Structure

ExoFinder-AI/
│
├── data/
│   └── processed/
│       └── koi_dataset.csv
│
├── preprocessing.py
├── download_data.py
├── model.py
├── train.py
├── evaluation.py
├── explainability.py
├── dashboard.py
│
├── requirements.txt
├── README.md
└── .gitignore

The project structure will evolve as development progresses.

Installation

Clone the repository:

git clone https://github.com/YOUR_USERNAME/ExoFinder-AI.git

Navigate into the project:

cd ExoFinder-AI

Install dependencies:

pip install -r requirements.txt

Running the Project

Run the data collection and preprocessing script:

python download_data.py

The processed data will be saved in the designated output directory.

Model training and dashboard instructions will be added as those components are implemented.

Expected Outcomes

* A CNN-based exoplanet classification model.
* A multimodal model combining light curves and pixel-level information.
* Comparative evaluation of both approaches.
* Explainable classification results.
* An interactive exoplanet visualization dashboard.

References

* NASA Exoplanet Archive
* NASA Kepler Mission
* Lightkurve Documentation
* MAST Archive

Project Status

Under Development

ExoFinder AI is an ongoing research project exploring multimodal deep learning and explainable AI for exoplanet detection and transit vetting.

Keywords

Exoplanets, Kepler, Transit Photometry, Deep Learning, CNN, Multimodal Learning, Pixel-Level Analysis, Explainable AI.