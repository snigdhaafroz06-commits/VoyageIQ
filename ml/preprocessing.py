from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Define the project root and dataset path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "titanic.csv"


# Define the selected input features
FEATURES = [
    "Pclass",
    "Sex",
    "Age",
    "SibSp",
    "Parch",
    "Fare",
    "Embarked"
]


# Define the target variable
TARGET = "Survived"


# Define numerical features
NUMERICAL_FEATURES = [
    "Age",
    "SibSp",
    "Parch",
    "Fare"
]


# Define categorical features
CATEGORICAL_FEATURES = [
    "Pclass",
    "Sex",
    "Embarked"
]


# Load the original Titanic dataset
def load_dataset():
    return pd.read_csv(DATA_PATH)


# Separate input features and target
def prepare_data(df):
    X = df[FEATURES].copy()
    y = df[TARGET].copy()

    return X, y


# Split the dataset into training and testing sets
def split_data(X, y):
    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


# Build a reusable preprocessing pipeline
def build_preprocessor():

    # Handle missing numerical values and scale features
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Handle missing categorical values and encode categories
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    # Combine numerical and categorical transformations
    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, NUMERICAL_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return preprocessor