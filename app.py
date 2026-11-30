from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from ml.predict import predict_survival

from utils.history import (
    load_history,
    add_prediction,
    clear_history
)

from utils.statistics import (
    get_summary_statistics,
    survival_distribution_chart,
    survival_by_sex_chart,
    survival_by_class_chart,
    age_distribution_chart,
    survival_by_port_chart
)


# Configure the Streamlit application
st.set_page_config(
    page_title="VoyageIQ",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# Define project file paths
BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "titanic_model.joblib"
DATA_PATH = BASE_DIR / "data" / "titanic.csv"
BANNER_PATH = BASE_DIR / "assets" / "banner.png"
CSS_PATH = BASE_DIR / "assets" / "style.css"


# Define readable passenger information labels
CLASS_LABELS = {
    1: "First Class",
    2: "Second Class",
    3: "Third Class"
}

PORT_LABELS = {
    "S": "Southampton",
    "C": "Cherbourg",
    "Q": "Queenstown"
}


# Load the custom stylesheet
def load_css():
    st.html(CSS_PATH)


# Load and cache the trained model
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


# Load and cache the Titanic dataset
@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


# Display a reusable section heading
def section_header(title, description):
    st.html(f"""
        <div class="section-heading">
            <h2>{title}</h2>
            <p>{description}</p>
        </div>
    """)


# Display a reusable panel heading
def panel_header(title, description):
    st.html(f"""
        <div class="panel-heading">{title}</div>
        <div class="panel-description">{description}</div>
    """)


# Display a chart inside a bordered panel
def display_chart(title, description, figure, key):

    with st.container(border=True):

        panel_header(title, description)

        st.plotly_chart(
            figure,
            width="stretch",
            theme=None,
            key=key,
            config={
                "displayModeBar": False,
                "scrollZoom": False
            }
        )


# Convert saved prediction records into a readable table
def prepare_history_table(history):

    rows = []

    for record in reversed(history):

        passenger = record["passenger"]

        timestamp = pd.to_datetime(
            record["timestamp"]
        ).strftime("%d %b %Y, %I:%M %p")

        rows.append({
            "ID": record["id"],
            "Date & Time": timestamp,
            "Passenger Class": CLASS_LABELS[
                passenger["Pclass"]
            ],
            "Sex": passenger["Sex"].capitalize(),
            "Age": passenger["Age"],
            "Ticket Fare (£)": passenger["Fare"],
            "Siblings / Spouses": passenger["SibSp"],
            "Parents / Children": passenger["Parch"],
            "Embarkation Port": PORT_LABELS[
                passenger["Embarked"]
            ],
            "Outcome": record["outcome"],
            "Survival Probability": (
                record["survival_probability"] * 100
            ),
            "Non-Survival Probability": (
                record["non_survival_probability"] * 100
            )
        })

    return pd.DataFrame(rows)


# Display the clear history confirmation dialog
@st.dialog("Clear Prediction History")
def confirm_clear_history():

    st.warning(
        "This will permanently delete all saved predictions. "
        "This action cannot be undone."
    )

    cancel_col, confirm_col = st.columns(2)

    with cancel_col:

        if st.button(
            "Cancel",
            width="stretch"
        ):
            st.rerun()

    with confirm_col:

        if st.button(
            "Clear History",
            type="primary",
            width="stretch"
        ):

            try:

                # Remove all records from the JSON file
                clear_history()

                st.session_state.history_cleared = True

                st.rerun()

            except Exception as error:

                st.error(
                    f"Unable to clear history: {error}"
                )


# Initialize application resources
try:

    load_css()
    model = load_model()
    df = load_dataset()

except Exception as error:

    st.error(f"Failed to initialize VoyageIQ: {error}")
    st.stop()


# Initialize application session state
if "active_page" not in st.session_state:
    st.session_state.active_page = "Survival Prediction"

if "prediction_result" not in st.session_state:
    st.session_state.prediction_result = None

if "history_cleared" not in st.session_state:
    st.session_state.history_cleared = False


# Update the active navigation page
def change_page(page):

    st.session_state.active_page = page
    st.session_state.prediction_result = None


# Display the full-width banner
st.image(
    str(BANNER_PATH),
    width="stretch"
)


# Define the navigation options
pages = [
    "Survival Prediction",
    "Passenger Statistics",
    "Prediction History"
]


# Display equally sized navigation buttons
navigation_columns = st.columns(3)

for column, page in zip(navigation_columns, pages):

    with column:

        st.button(
            page,
            key=f"nav_{page}",
            type=(
                "primary"
                if st.session_state.active_page == page
                else "secondary"
            ),
            width="stretch",
            on_click=change_page,
            args=(page,)
        )


# Display the survival prediction page
if st.session_state.active_page == "Survival Prediction":

    section_header(
        "Survival Prediction",
        "Explore estimated survival outcomes through "
        "a Titanic passenger profile."
    )

    with st.container(key="prediction_layout"):

        # Create equal-height prediction panels
        form_col, result_col = st.columns(
            [1.4, 1],
            gap="small",
            vertical_alignment="top",
            border=True
        )

        # Display the passenger information panel
        with form_col:

            panel_header(
                "Passenger Details",
                "Provide personal and travel information."
            )

            with st.form("passenger_form", border=False):

                # Collect passenger class and sex
                col1, col2 = st.columns(2)

                with col1:

                    pclass = st.selectbox(
                        "Passenger Class",
                        options=[1, 2, 3],
                        index=None,
                        placeholder="Select passenger class",
                        format_func=lambda value: CLASS_LABELS[value]
                    )

                with col2:

                    sex = st.selectbox(
                        "Sex",
                        options=["female", "male"],
                        index=None,
                        placeholder="Select sex",
                        format_func=str.capitalize
                    )

                # Collect passenger age and ticket fare
                col3, col4 = st.columns(2)

                with col3:

                    age = st.number_input(
                        "Age (years)",
                        min_value=0.0,
                        max_value=100.0,
                        value=None,
                        placeholder="Enter age",
                        step=1.0,
                        format="%.2f"
                    )

                with col4:

                    fare = st.number_input(
                        "Ticket Fare (£)",
                        min_value=0.0,
                        value=None,
                        placeholder="Enter fare",
                        step=1.0,
                        format="%.2f"
                    )

                # Collect family information
                col5, col6 = st.columns(2)

                with col5:

                    sibsp = st.number_input(
                        "Siblings / Spouses",
                        min_value=0,
                        value=None,
                        placeholder="Enter number",
                        step=1
                    )

                with col6:

                    parch = st.number_input(
                        "Parents / Children",
                        min_value=0,
                        value=None,
                        placeholder="Enter number",
                        step=1
                    )

                # Collect the port of embarkation
                embarked = st.selectbox(
                    "Port of Embarkation",
                    options=["S", "C", "Q"],
                    index=None,
                    placeholder="Select departure port",
                    format_func=lambda value: PORT_LABELS[value]
                )

                # Submit the passenger profile
                submitted = st.form_submit_button(
                    "Predict Survival",
                    type="primary",
                    width="stretch"
                )

        # Display the prediction results panel
        with result_col:

            panel_header(
                "Prediction Results",
                "Estimated survival outcome and probability."
            )

            # Process the submitted passenger information
            if submitted:

                inputs = [
                    pclass,
                    sex,
                    age,
                    fare,
                    sibsp,
                    parch,
                    embarked
                ]

                # Validate all required passenger fields
                if any(value is None for value in inputs):

                    st.session_state.prediction_result = None

                    st.warning(
                        "Please complete all passenger fields "
                        "before generating a prediction."
                    )

                else:

                    # Create the passenger input dictionary
                    passenger = {
                        "Pclass": pclass,
                        "Sex": sex,
                        "Age": age,
                        "SibSp": sibsp,
                        "Parch": parch,
                        "Fare": fare,
                        "Embarked": embarked
                    }

                    try:

                        # Generate the survival prediction
                        result = predict_survival(
                            model,
                            passenger
                        )

                        st.session_state.prediction_result = result

                    except Exception as error:

                        st.session_state.prediction_result = None

                        st.error(
                            f"Prediction failed: {error}"
                        )

                    else:

                        try:

                            # Automatically save the successful prediction
                            add_prediction(
                                passenger,
                                result
                            )

                            st.toast(
                                "Prediction saved to history.",
                                icon="✅"
                            )

                        except Exception as error:

                            st.warning(
                                "Prediction generated successfully, "
                                f"but history could not be saved: {error}"
                            )

            # Retrieve the latest prediction
            result = st.session_state.prediction_result

            if result is not None:

                outcome = result["outcome"]

                survival = (
                    result["survival_probability"] * 100
                )

                non_survival = (
                    result["non_survival_probability"] * 100
                )

                # Select the appropriate result style
                if result["prediction"] == 1:

                    result_class = "survived"
                    result_icon = "✓"

                else:

                    result_class = "not-survived"
                    result_icon = "✕"

                # Display the predicted survival outcome
                st.html(f"""
                    <div class="prediction-outcome {result_class}">

                        <div class="outcome-icon">
                            {result_icon}
                        </div>

                        <div class="outcome-label">
                            Predicted Outcome
                        </div>

                        <div class="outcome-title">
                            {outcome}
                        </div>

                    </div>
                """)

                # Display the estimated class probabilities
                st.html(f"""
                    <div class="probability-section">

                        <div class="probability-row">
                            <span>Survival Probability</span>
                            <strong>{survival:.2f}%</strong>
                        </div>

                        <div class="probability-track">
                            <div
                                class="probability-fill survival-fill"
                                style="width: {survival:.2f}%;">
                            </div>
                        </div>

                        <div class="probability-row">
                            <span>Non-Survival Probability</span>
                            <strong>{non_survival:.2f}%</strong>
                        </div>

                        <div class="probability-track">
                            <div
                                class="probability-fill non-survival-fill"
                                style="width: {non_survival:.2f}%;">
                            </div>
                        </div>

                    </div>
                """)

                st.caption(
                    "Probabilities are statistical estimates "
                    "generated by the trained model."
                )

            else:

                # Display the initial empty result state
                st.html("""
                    <div class="result-placeholder">

                        <div class="result-symbol">⚓</div>

                        <h4>Awaiting Prediction</h4>

                        <p>
                            Complete the passenger profile
                            to generate an estimated
                            survival outcome.
                        </p>

                    </div>
                """)

            # Display the selected model information
            st.html("""
                <div class="model-information">

                    <div class="model-row">
                        <span class="model-label">
                            Prediction Model
                        </span>
                        <span class="model-value">
                            SVM
                        </span>
                    </div>

                    <div class="model-row">
                        <span class="model-label">
                            Test Accuracy
                        </span>
                        <span class="model-value">
                            78.21%
                        </span>
                    </div>

                    <div class="model-row">
                        <span class="model-label">
                            F1 Score
                        </span>
                        <span class="model-value">
                            72.34%
                        </span>
                    </div>

                    <div class="model-row">
                        <span class="model-label">
                            ROC-AUC
                        </span>
                        <span class="model-value">
                            81.48%
                        </span>
                    </div>

                </div>
            """)


# Display the passenger statistics page
elif st.session_state.active_page == "Passenger Statistics":

    section_header(
        "Passenger Statistics",
        "Explore historical passenger demographics "
        "and survival patterns."
    )

    # Calculate historical passenger statistics
    stats = get_summary_statistics(df)

    # Display the main statistical indicators
    col1, col2, col3, col4 = st.columns(
        4,
        gap="small"
    )

    col1.metric(
        "Total Passengers",
        f"{stats['total']:,}"
    )

    col2.metric(
        "Survived",
        f"{stats['survived']:,}"
    )

    col3.metric(
        "Not Survived",
        f"{stats['not_survived']:,}"
    )

    col4.metric(
        "Survival Rate",
        f"{stats['survival_rate']:.2f}%"
    )

    # Display overall survival and sex-based analysis
    row1_col1, row1_col2 = st.columns(
        2,
        gap="small"
    )

    with row1_col1:

        display_chart(
            "Survival Distribution",
            "Overall survival outcomes in the dataset.",
            survival_distribution_chart(df),
            "survival_distribution"
        )

    with row1_col2:

        display_chart(
            "Survival Rate by Sex",
            "Compare female and male survival rates.",
            survival_by_sex_chart(df),
            "survival_by_sex"
        )

    # Display passenger class and age analysis
    row2_col1, row2_col2 = st.columns(
        2,
        gap="small"
    )

    with row2_col1:

        display_chart(
            "Survival Rate by Class",
            "Compare survival rates across passenger classes.",
            survival_by_class_chart(df),
            "survival_by_class"
        )

    with row2_col2:

        display_chart(
            "Passenger Age Distribution",
            "Age distribution of passengers with recorded ages.",
            age_distribution_chart(df),
            "age_distribution"
        )

    # Display embarkation port analysis
    display_chart(
        "Survival Rate by Embarkation Port",
        "Compare survival rates across departure ports.",
        survival_by_port_chart(df),
        "survival_by_port"
    )

    # Display the historical dataset information
    with st.container(border=True):

        panel_header(
            "About the Dataset",
            "Source and interpretation of historical statistics."
        )

        st.markdown(
            "The statistics presented on this page are calculated "
            "from the Titanic training dataset containing "
            f"**{len(df):,} passenger records**. "
            "These represent recorded historical outcomes, "
            "not machine learning predictions."
        )

        st.caption(
            "Records with missing ages or embarkation ports "
            "are excluded from their respective charts."
        )


# Display the prediction history page
elif st.session_state.active_page == "Prediction History":

    section_header(
        "Prediction History",
        "Review and manage previously saved passenger predictions."
    )

    # Display confirmation after clearing history
    if st.session_state.history_cleared:

        st.toast(
            "Prediction history cleared successfully.",
            icon="✅"
        )

        st.session_state.history_cleared = False

    # Load saved prediction records
    try:

        history = load_history()

    except Exception as error:

        history = None

        st.error(
            f"Unable to load prediction history: {error}"
        )

    if history is not None:

        # Calculate prediction history statistics
        total_predictions = len(history)

        survived_predictions = sum(
            record["prediction"] == 1
            for record in history
        )

        not_survived_predictions = (
            total_predictions - survived_predictions
        )

        # Display prediction history summary cards
        col1, col2, col3 = st.columns(
            3,
            gap="small"
        )

        col1.metric(
            "Total Predictions",
            total_predictions
        )

        col2.metric(
            "Predicted Survived",
            survived_predictions
        )

        col3.metric(
            "Predicted Not Survived",
            not_survived_predictions
        )

        # Display saved prediction records
        with st.container(border=True):

            panel_header(
                "Saved Predictions",
                "All successfully saved passenger predictions."
            )

            if history:

                # Display filtering and history management controls
                filter_col, action_col = st.columns(
                    [3, 1],
                    vertical_alignment="bottom"
                )

                with filter_col:

                    selected_outcome = st.selectbox(
                        "Filter by Outcome",
                        options=[
                            "All Outcomes",
                            "Survived",
                            "Not Survived"
                        ]
                    )

                with action_col:

                    if st.button(
                        "Clear History",
                        width="stretch"
                    ):

                        confirm_clear_history()

                # Filter prediction records by outcome
                if selected_outcome == "All Outcomes":

                    filtered_history = history

                else:

                    filtered_history = [
                        record
                        for record in history
                        if record["outcome"] == selected_outcome
                    ]

                if filtered_history:

                    # Convert filtered records into a table
                    history_df = prepare_history_table(
                        filtered_history
                    )

                    # Display the saved prediction table
                    st.dataframe(
                        history_df,
                        width="stretch",
                        hide_index=True,
                        column_config={
                            "ID": st.column_config.NumberColumn(
                                "ID",
                                format="%d"
                            ),
                            "Age": st.column_config.NumberColumn(
                                "Age",
                                format="%.2f"
                            ),
                            "Ticket Fare (£)": (
                                st.column_config.NumberColumn(
                                    "Ticket Fare (£)",
                                    format="£%.2f"
                                )
                            ),
                            "Survival Probability": (
                                st.column_config.ProgressColumn(
                                    "Survival Probability",
                                    min_value=0,
                                    max_value=100,
                                    format="%.2f%%"
                                )
                            ),
                            "Non-Survival Probability": (
                                st.column_config.ProgressColumn(
                                    "Non-Survival Probability",
                                    min_value=0,
                                    max_value=100,
                                    format="%.2f%%"
                                )
                            )
                        }
                    )

                    st.caption(
                        f"Showing {len(filtered_history)} "
                        f"of {total_predictions} saved predictions."
                    )

                else:

                    st.info(
                        "No predictions match the selected outcome."
                    )

            else:

                # Display the empty prediction history state
                st.html("""
                    <div class="result-placeholder">

                        <div class="result-symbol">◷</div>

                        <h4>No Saved Predictions</h4>

                        <p>
                            Generate a survival prediction
                            to automatically save your first
                            passenger record.
                        </p>

                    </div>
                """)

        # Display information about local storage
        st.caption(
            "Prediction records are automatically saved "
            "to local JSON storage and retained after "
            "restarting the application."
        )


# Display the application footer
st.html("""
    <div class="app-footer">

        <div class="footer-main">

            <div class="footer-brand">
                VoyageIQ
            </div>

            <div class="footer-credit">
                Machine Learning Project · Group 9 · UODA
            </div>

        </div>

        <div class="footer-disclaimer">
            Developed for educational purposes using
            historical Titanic passenger data.
            Predictions are statistical estimates
            and do not represent historical facts.
        </div>

    </div>
""")