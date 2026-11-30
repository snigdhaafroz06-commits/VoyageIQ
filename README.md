
<p align="center">
  <img src="assets/banner.png" alt="VoyageIQ Banner" width="100%">
</p>

<h1 align="center">VoyageIQ</h1>

<p align="center">
  Titanic Survival Prediction & Analytics
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/Streamlit-Web_App-FF4B4B?logo=streamlit&logoColor=white">
  <img src="https://img.shields.io/badge/Scikit--learn-Machine_Learning-F7931E?logo=scikitlearn&logoColor=white">
  <img src="https://img.shields.io/badge/Plotly-Analytics-3F4F75?logo=plotly&logoColor=white">
  <img src="https://img.shields.io/badge/Status-Development_Complete-2E8B57">
</p>

---

## Overview

VoyageIQ is a machine learning-based web application designed to predict Titanic passenger survival outcomes and explore historical passenger survival patterns through interactive data visualizations.

The project implements a complete machine learning workflow, including exploratory data analysis, data preprocessing, model comparison, hyperparameter optimization, model evaluation, and web application integration.

Developed as an academic Machine Learning project by Group 9 at the University of Development Alternative (UODA).

## Features

### Survival Prediction

- Interactive passenger information form
- Machine learning-based survival classification
- Survival and non-survival probability estimation
- Input validation and error handling
- Color-coded prediction results
- Model performance information

### Passenger Statistics

- Historical passenger summary statistics
- Overall survival distribution
- Survival rate by passenger sex
- Survival rate by passenger class
- Passenger age distribution
- Survival rate by embarkation port
- Interactive Plotly visualizations

### Prediction History

- Automatic prediction record saving
- Persistent JSON-based storage
- Passenger information and prediction timestamps
- Survival and non-survival probabilities
- Outcome-based filtering
- Prediction summary statistics
- History deletion with confirmation
- Local persistence across application restarts

## Dataset

The project uses the Titanic training dataset from Kaggle's Titanic - Machine Learning from Disaster competition.

[Dataset Source](https://www.kaggle.com/competitions/titanic/data)

| Description | Value |
|---|---:|
| Total passenger records | 891 |
| Original dataset columns | 12 |
| Selected input features | 7 |
| Target variable | Survived |
| Survived passengers | 342 |
| Non-survived passengers | 549 |
| Historical survival rate | 38.38% |

### Input Features

| Feature | Description |
|---|---|
| Pclass | Passenger ticket class |
| Sex | Passenger sex |
| Age | Passenger age |
| SibSp | Number of siblings or spouses aboard |
| Parch | Number of parents or children aboard |
| Fare | Passenger ticket fare |
| Embarked | Port of embarkation |

### Target Variable

- `0` — Not Survived
- `1` — Survived

## Machine Learning Workflow

1. Dataset loading and exploration
2. Missing value and distribution analysis
3. Feature selection
4. Stratified training and testing split
5. Numerical and categorical preprocessing
6. Baseline model training
7. Five-fold stratified cross-validation
8. Hyperparameter optimization using GridSearchCV
9. Model comparison and selection
10. Final model evaluation
11. Model serialization using Joblib
12. Streamlit application integration

## Data Preprocessing

The preprocessing pipeline applies different transformations to numerical and categorical features.

| Feature Type | Preprocessing Method |
|---|---|
| Numerical | Median imputation |
| Numerical | StandardScaler |
| Categorical | Most frequent imputation |
| Categorical | One-hot encoding |

The preprocessing operations are integrated into a scikit-learn pipeline to ensure consistent transformations during model training and prediction.

The dataset was divided into 80% training data and 20% testing data using stratified sampling.

## Model Comparison

Five classification algorithms were trained and optimized using GridSearchCV with five-fold stratified cross-validation.

| Model | Baseline F1 | Optimized F1 | Optimized ROC-AUC |
|---|---:|---:|---:|
| Support Vector Machine | 0.7447 | 0.7667 | 0.8381 |
| Random Forest | 0.7294 | 0.7657 | 0.8740 |
| Decision Tree | 0.6959 | 0.7448 | 0.8398 |
| K-Nearest Neighbors | 0.7175 | 0.7401 | 0.8551 |
| Logistic Regression | 0.7301 | 0.7305 | 0.8530 |

The reported values represent mean cross-validation performance on the training dataset.

A total of 194 hyperparameter combinations were evaluated, resulting in 970 cross-validation fits, excluding final estimator refits.

Support Vector Machine was selected based on its highest cross-validation F1 score.

## Final Model

**Selected Algorithm:** Support Vector Machine (SVM)

### Optimized Hyperparameters

| Parameter | Value |
|---|---|
| C | 10 |
| Kernel | RBF |
| Gamma | Scale |
| Class Weight | Balanced |
| Probability | True |

### Test Performance

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 78.21% |
| Precision | 70.83% |
| Recall | 73.91% |
| F1 Score | 72.34% |
| ROC-AUC | 81.48% |

### Confusion Matrix

| Actual / Predicted | Not Survived | Survived |
|---|---:|---:|
| Not Survived | 89 | 21 |
| Survived | 18 | 51 |

The final model correctly classified 140 out of 179 held-out test records.

The complete fitted preprocessing and classification pipeline is stored in:

`models/titanic_model.joblib`

## System Architecture

```mermaid
flowchart TD
    A[Titanic Dataset] --> B[Exploratory Data Analysis]
    A --> C[Data Preprocessing]
    C --> D[Model Training]
    D --> E[Hyperparameter Optimization]
    E --> F[Model Evaluation and Selection]
    F --> G[Saved SVM Pipeline]

    H[Streamlit Application] --> I[Survival Prediction]
    H --> J[Passenger Statistics]
    H --> K[Prediction History]

    I --> L[Prediction Module]
    G --> L
    L --> M[Prediction Results]

    A --> N[Statistics Module]
    N --> J

    M --> O[History Module]
    O <--> P[JSON Storage]
    P --> K
```

## Project Structure

```text
VoyageIQ/
│
├── .streamlit/
│   └── config.toml
│
├── assets/
│   ├── banner.png
│   └── style.css
│
├── data/
│   └── titanic.csv
│
├── ml/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train_models.py
│   └── predict.py
│
├── models/
│   └── titanic_model.joblib
│
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   └── 02_model_training.ipynb
│
├── utils/
│   ├── __init__.py
│   ├── statistics.py
│   └── history.py
│
├── app.py
├── requirements.txt
├── README.md
└── .gitignore
```

The `data/prediction_history.json` file is automatically generated during application execution and is excluded from version control.

## Module Responsibilities

| File | Responsibility |
|---|---|
| app.py | Main application and page integration |
| ml/preprocessing.py | Feature selection and preprocessing |
| ml/train_models.py | Model training and optimization |
| ml/predict.py | Prediction and probability generation |
| utils/statistics.py | Statistical analysis and interactive charts |
| utils/history.py | Persistent JSON history management |
| assets/style.css | Custom application styling |
| assets/banner.png | Application branding |
| .streamlit/config.toml | Streamlit theme configuration |
| models/titanic_model.joblib | Trained machine learning pipeline |

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| SciPy | Scientific computing |
| Streamlit | Web application development |
| Plotly | Interactive visualizations |
| Matplotlib | Exploratory visualizations |
| Seaborn | Statistical visualizations |
| Joblib | Model serialization |
| JSON | Persistent prediction storage |
| Jupyter Notebook | Machine learning experimentation |
| CSS | Custom interface styling |

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Conda (recommended)

### 1. Clone the Repository

```bash
git clone https://github.com/snigdhaafroz06-commits/VoyageIQ.git
cd VoyageIQ
```

### 2. Create a Virtual Environment

```bash
conda create -n voyageiq python=3.11 -y
conda activate voyageiq
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

```bash
streamlit run app.py
```

The application will be available at:

```text
http://localhost:8501
```

## Application Usage

### Generate a Prediction

1. Open the Survival Prediction page.
2. Complete the passenger information form.
3. Click Predict Survival.
4. Review the predicted outcome and probabilities.
5. The prediction is automatically saved to history.

### Explore Passenger Statistics

1. Open the Passenger Statistics page.
2. Review the historical survival summary.
3. Explore the interactive charts.

### Manage Prediction History

1. Open the Prediction History page.
2. Review previously saved predictions.
3. Filter records by predicted outcome.
4. Use Clear History to remove saved records when necessary.

## Testing

The application was evaluated through 14 manual functional test cases.

| Test Case | Status |
|---|---|
| Survival prediction | Passed |
| Non-survival prediction | Passed |
| Incomplete input validation | Passed |
| Zero-value input validation | Passed |
| Automatic JSON saving | Passed |
| History table accuracy | Passed |
| Outcome filtering | Passed |
| Duplicate prevention during ordinary reruns | Passed |
| Browser refresh persistence | Passed |
| Application restart persistence | Passed |
| Cancel history deletion | Passed |
| Confirm history deletion | Passed |
| Empty history state | Passed |
| Prediction after clearing history | Passed |

All planned local functional tests passed.

## Limitations

- The model is trained on a limited historical dataset.
- Predictions are statistical estimates rather than guaranteed outcomes.
- Local JSON storage does not provide concurrent-write protection.
- Prediction history may be lost when a cloud hosting environment resets its filesystem.
- Prediction history may be shared between users of the same deployed application instance.
- The application is intended for educational purposes.

## Project Information

| Information | Details |
|---|---|
| Project Name | VoyageIQ |
| Project Type | Machine Learning Web Application |
| Course | Machine Learning |
| Group | Group 9 |
| Department | Computer Science and Engineering |
| University | University of Development Alternative (UODA) |

## Acknowledgements

- University of Development Alternative (UODA)
- Kaggle Titanic Dataset
- Scikit-learn
- Streamlit
- Plotly

## Disclaimer

VoyageIQ is developed for educational purposes using historical Titanic passenger data. Its predictions are statistical estimates and should not be interpreted as historical facts or guaranteed survival outcomes.

---

<p align="center">
  <strong>VoyageIQ — Titanic Survival Prediction & Analytics</strong>
  <br>
  Machine Learning Project · Group 9 · UODA
</p>
