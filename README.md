ExoFinder AI

Multimodal Deep Learning for Exoplanet Detection and Transit Vetting

Overview

ExoFinder AI is a deep learning research project focused on detecting potential exoplanets and distinguishing genuine planetary signals from false positives using observational data from NASA’s Kepler Space Telescope.

The project explores the application of Convolutional Neural Networks (CNNs) and multimodal deep learning techniques to analyze stellar light curves and investigate the potential contribution of pixel-level information to exoplanet classification.

The primary goal is to develop an intelligent classification system that can identify transit patterns, evaluate exoplanet candidates, and provide interpretable predictions.

Research Objectives

* Develop a deep learning model for exoplanet transit classification.
* Analyze global and local representations of stellar light curves.
* Investigate the use of pixel-level information for improved classification.
* Compare baseline CNN and multimodal model performance.
* Explore Explainable AI techniques to interpret model predictions.
* Develop an interactive dashboard for visualizing classification results.

Dataset

The project uses data from NASA’s Kepler mission, particularly the Kepler Objects of Interest (KOI) catalogue.

The target research dataset consists of approximately 2,000 balanced samples representing:

* Confirmed exoplanets.
* False-positive candidates.

Current Dataset Status

An initial sample of 30 signals was selected to develop and test the data collection and preprocessing pipeline.

Description	Status
Target dataset	2,000 samples
Initial processing sample	30 samples
Data collection pipeline	Under development
Full dataset processing	Pending

Processing the complete dataset requires retrieving and preparing individual Kepler light curves.

The initial sample serves as a foundation for validating the preprocessing workflow before scaling up to the full dataset.

Methodology

1. Data Collection

Kepler Objects of Interest and their corresponding stellar light curves are collected using the Lightkurve library and relevant astronomical data archives.

2. Data Preprocessing

The collected light curves undergo preprocessing operations, including:

* Flux normalization.
* Light-curve detrending.
* Phase folding using orbital period and transit epoch.
* Flux extraction.
* Fixed-size input preparation.

These operations help standardize the observational data for deep learning.

3. Dual Light-Curve Representation

The project explores two complementary representations of stellar light curves:

Global Representation

* Captures the overall orbital phase.
* Provides information about the complete light-curve pattern.

Local Representation

* Focuses on the transit region.
* Captures detailed transit-related variations.

Combining these representations aims to provide the model with both global and localized information.

4. CNN Baseline Model

A Convolutional Neural Network is used as the baseline deep learning approach for analyzing light-curve representations.

The model aims to distinguish potential exoplanet signals from false-positive signals by learning relevant transit patterns.

5. Multimodal Learning

The proposed multimodal approach explores combining stellar light-curve information with pixel-level observations from Kepler data.

This approach investigates whether incorporating additional spatial information can improve classification performance.

6. Explainable AI

Explainable AI techniques are planned to help interpret model predictions and identify important regions of the input signals influencing classification decisions.

7. Interactive Dashboard

An interactive dashboard is part of the project development plan.

The intended dashboard will provide:

* Processed light-curve visualizations.
* Classification scores.
* Prediction results.
* Estimated planetary radius.
* Explainability visualizations.

Model Evaluation

The classification models will be evaluated using standard machine learning metrics:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC

To reduce data leakage, observations belonging to the same star should remain within a single dataset split.

Technology Stack

Technology	Purpose
Python	Core programming language
NumPy	Numerical computation
Pandas	Data processing and manipulation
Lightkurve	Kepler light-curve retrieval and analysis
Scikit-learn	Data splitting and model evaluation
TensorFlow / Keras	Deep learning and CNN implementation
Matplotlib	Data visualization
Streamlit	Interactive dashboard development

Project Structure

-exoplanet-classification/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   ├── kepler_757076.fits
│   │   └── koi_catalogue.csv
│   │
│   └── processed/
│       ├── koi_dataset.csv
│       └── training_data.npz
│
├── models/
│   ├── exofinder_cnn.keras
│   └── exofinder_cnn_old.keras
│
├── src/
│   ├── data_collection.py
│   ├── koi_dataset.py
│   ├── prepare_training_data.py
│   ├── preprocessing.py
│   ├── baseline_model.py
│   ├── train_model.py
│   └── predict.py
│
├── requirements.txt
├── README.md
└── .gitignore

Installation and Dependencies

The project dependencies are listed in requirements.txt.

Install the required packages in your Python environment:

pip install -r requirements.txt

Running the Project

The project contains separate modules for data collection, preprocessing, model training, and prediction.

The main Python components include:

* data_collection.py – Data collection.
* koi_dataset.py – KOI dataset preparation.
* prepare_training_data.py – Training data preparation.
* preprocessing.py – Light-curve preprocessing.
* baseline_model.py – Baseline model implementation.
* train_model.py – Model training.
* predict.py – Prediction functionality.
* app.py – Dashboard application.

These components form the development pipeline for the ExoFinder AI classification system.

Expected Outcomes

The project aims to achieve the following:

* A CNN-based exoplanet classification model.
* Analysis of global and local light-curve representations.
* Investigation of multimodal learning using pixel-level information.
* Comparative evaluation of classification approaches.
* Explainable predictions for improved model interpretability.
* An interactive visualization dashboard.

References and Data Sources

* NASA Exoplanet Archive
* NASA Kepler Mission
* Lightkurve Documentation
* Mikulski Archive for Space Telescopes (MAST)

Project Status

Under Development

ExoFinder AI is an ongoing research project exploring deep learning approaches for exoplanet detection and transit vetting.

The initial data collection and preprocessing workflow is being developed using a smaller sample before expanding to the target dataset.

Future development will focus on scaling the dataset, improving classification performance, exploring multimodal learning, and implementing explainability and visualization capabilities.

Keywords

Exoplanet Detection, Kepler Mission, Transit Photometry, Light Curves, Deep Learning, Convolutional Neural Networks, Multimodal Learning, Machine Learning, Explainable AI, Astronomical Data Analysis.
