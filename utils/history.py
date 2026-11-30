import json

from pathlib import Path
from datetime import datetime


# Define the prediction history file path
BASE_DIR = Path(__file__).resolve().parent.parent
HISTORY_PATH = BASE_DIR / "data" / "prediction_history.json"


# Load previously saved prediction records
def load_history():

    # Handle a missing history file
    if not HISTORY_PATH.exists():
        return []

    # Read the contents of the JSON file
    content = HISTORY_PATH.read_text(
        encoding="utf-8"
    ).strip()

    # Handle an empty history file
    if not content:
        return []

    # Convert JSON content into a Python list
    history = json.loads(content)

    # Validate the history format
    if not isinstance(history, list):
        raise ValueError("Invalid prediction history format.")

    return history


# Save the complete prediction history list
def save_history(history):

    HISTORY_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Write to a temporary file before replacing the history
    temp_path = HISTORY_PATH.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as file:

        json.dump(
            history,
            file,
            indent=4,
            ensure_ascii=False
        )

    temp_path.replace(HISTORY_PATH)


# Add a new prediction record
def add_prediction(passenger, result):

    history = load_history()

    # Generate the next prediction ID
    prediction_id = max(
        (record["id"] for record in history),
        default=0
    ) + 1

    # Create a dictionary for the prediction record
    record = {
        "id": prediction_id,
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "passenger": passenger,
        "prediction": result["prediction"],
        "outcome": result["outcome"],
        "survival_probability": result["survival_probability"],
        "non_survival_probability": result["non_survival_probability"]
    }

    # Append the record and update the JSON file
    history.append(record)

    save_history(history)

    return record


# Remove all saved prediction records
def clear_history():

    save_history([])