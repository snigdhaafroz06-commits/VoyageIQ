import pandas as pd

# Import classification algorithms
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# Import pipeline and cross-validation tools
from sklearn.pipeline import Pipeline
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    GridSearchCV
)

# Import the reusable preprocessing pipeline
from ml.preprocessing import build_preprocessor


# Define the baseline classification models
def get_baseline_models():

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),

        "KNN": KNeighborsClassifier(),

        "Decision Tree": DecisionTreeClassifier(
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            random_state=42
        ),

        "SVM": SVC(
            random_state=42
        )
    }

    return models


# Combine preprocessing and classification
def build_model_pipeline(model):

    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", model)
    ])

    return pipeline


# Configure stratified cross-validation
def get_cross_validator():

    return StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )


# Evaluate baseline models using cross-validation
def evaluate_baseline_models(X_train, y_train):

    models = get_baseline_models()
    cv = get_cross_validator()

    # Define the evaluation metrics
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    results = []

    # Train and evaluate each classification model
    for name, model in models.items():

        pipeline = build_model_pipeline(model)

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            error_score="raise"
        )

        # Store the average cross-validation scores
        results.append({
            "Model": name,
            "Accuracy": scores["test_accuracy"].mean(),
            "Precision": scores["test_precision"].mean(),
            "Recall": scores["test_recall"].mean(),
            "F1 Score": scores["test_f1"].mean(),
            "ROC AUC": scores["test_roc_auc"].mean(),
            "F1 Std": scores["test_f1"].std()
        })

    # Create the baseline model comparison table
    results_df = pd.DataFrame(results)

    # Rank baseline models by F1-score
    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    ).reset_index(drop=True)

    return results_df


# Define hyperparameter search grids for each classifier
def get_parameter_grids():

    parameter_grids = {

        "Logistic Regression": {
            "classifier__C": [0.01, 0.1, 1, 10, 100],
            "classifier__class_weight": [None, "balanced"]
        },

        "KNN": {
            "classifier__n_neighbors": [3, 5, 7, 9, 11, 15],
            "classifier__weights": ["uniform", "distance"],
            "classifier__metric": ["euclidean", "manhattan"]
        },

        "Decision Tree": {
            "classifier__max_depth": [3, 5, 7, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__class_weight": [None, "balanced"]
        },

        "Random Forest": {
            "classifier__n_estimators": [100, 200],
            "classifier__max_depth": [5, 10, None],
            "classifier__min_samples_split": [2, 5],
            "classifier__min_samples_leaf": [1, 2],
            "classifier__class_weight": [None, "balanced"]
        },

        "SVM": [
            {
                "classifier__C": [0.1, 1, 10, 100],
                "classifier__kernel": ["linear"],
                "classifier__class_weight": [None, "balanced"]
            },
            {
                "classifier__C": [0.1, 1, 10, 100],
                "classifier__kernel": ["rbf"],
                "classifier__gamma": ["scale", 0.01, 0.1, 1],
                "classifier__class_weight": [None, "balanced"]
            }
        ]
    }

    return parameter_grids


# Tune all classification models using grid search
def tune_models(X_train, y_train):

    models = get_baseline_models()
    parameter_grids = get_parameter_grids()
    cv = get_cross_validator()

    # Define the evaluation metrics
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    # Initialize containers for tuning results
    results = []
    tuned_models = {}
    best_parameters = {}

    # Tune each classification model
    for name, model in models.items():

        print(f"Tuning {name}...")

        pipeline = build_model_pipeline(model)

        # Configure exhaustive hyperparameter search
        grid_search = GridSearchCV(
            estimator=pipeline,
            param_grid=parameter_grids[name],
            scoring=scoring,
            refit="f1",
            cv=cv,
            n_jobs=-1,
            error_score="raise",
            return_train_score=False
        )

        # Train and evaluate hyperparameter combinations
        grid_search.fit(X_train, y_train)

        # Retrieve the best hyperparameter configuration
        best_index = grid_search.best_index_
        cv_results = grid_search.cv_results_

        # Store the best fitted model pipeline
        tuned_models[name] = grid_search.best_estimator_

        # Store the optimal hyperparameters
        best_parameters[name] = grid_search.best_params_

        # Store cross-validation performance
        results.append({
            "Model": name,
            "Accuracy": cv_results["mean_test_accuracy"][best_index],
            "Precision": cv_results["mean_test_precision"][best_index],
            "Recall": cv_results["mean_test_recall"][best_index],
            "F1 Score": cv_results["mean_test_f1"][best_index],
            "ROC AUC": cv_results["mean_test_roc_auc"][best_index],
            "F1 Std": cv_results["std_test_f1"][best_index]
        })

        # Display tuning progress
        print(f"Best F1 Score: {grid_search.best_score_:.4f}")
        print("-" * 50)

    # Create the tuned model comparison table
    results_df = pd.DataFrame(results)

    # Rank tuned models by F1-score
    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    ).reset_index(drop=True)

    return results_df, tuned_models, best_parameters