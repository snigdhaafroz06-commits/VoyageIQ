import pandas as pd

from ml.preprocessing import FEATURES


# Convert passenger information into the model's input format
def prepare_passenger_data(passenger):

    passenger_df = pd.DataFrame(
        [passenger],
        columns=FEATURES
    )

    return passenger_df


# Generate the survival prediction and probabilities
def predict_survival(model, passenger):

    passenger_df = prepare_passenger_data(passenger)

    # Predict the passenger's survival class
    prediction = int(model.predict(passenger_df)[0])

    # Calculate probabilities for both survival classes
    probabilities = model.predict_proba(passenger_df)[0]

    # Identify the probability of each class
    class_labels = list(model.classes_)

    survival_probability = float(
        probabilities[class_labels.index(1)]
    )

    non_survival_probability = float(
        probabilities[class_labels.index(0)]
    )

    # Convert the numerical prediction into a readable result
    outcome = (
        "Survived"
        if prediction == 1
        else "Not Survived"
    )

    # Return the prediction results as a dictionary
    return {
        "prediction": prediction,
        "outcome": outcome,
        "survival_probability": survival_probability,
        "non_survival_probability": non_survival_probability
    }