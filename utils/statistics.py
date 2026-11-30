import plotly.express as px


# Define the application chart colors
GOLD = "#C7A46E"
GREEN = "#4E927F"
RED = "#C16C65"
TEXT = "#F5F3EE"
MUTED = "#9AAEBD"
GRID = "#294054"


# Apply consistent styling to all charts
def style_chart(fig):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            color=TEXT,
            size=12
        ),
        margin=dict(
            l=15,
            r=15,
            t=20,
            b=15
        ),
        height=300,
        legend=dict(
            orientation="h",
            x=0.5,
            xanchor="center",
            y=-0.15
        )
    )

    fig.update_xaxes(
        showgrid=False,
        color=MUTED
    )

    fig.update_yaxes(
        gridcolor=GRID,
        color=MUTED,
        zeroline=False
    )

    return fig


# Calculate the main passenger statistics
def get_summary_statistics(df):

    total = len(df)
    survived = int(df["Survived"].sum())
    not_survived = total - survived

    return {
        "total": total,
        "survived": survived,
        "not_survived": not_survived,
        "survival_rate": survived / total * 100
    }


# Create the survival distribution donut chart
def survival_distribution_chart(df):

    counts = df["Survived"].value_counts().reset_index()

    counts.columns = ["Outcome", "Passengers"]

    counts["Outcome"] = counts["Outcome"].map({
        0: "Not Survived",
        1: "Survived"
    })

    fig = px.pie(
        counts,
        names="Outcome",
        values="Passengers",
        hole=0.65,
        color="Outcome",
        color_discrete_map={
            "Survived": GREEN,
            "Not Survived": RED
        }
    )

    fig.update_traces(
        textinfo="percent",
        textposition="inside"
    )

    fig.add_annotation(
        text=f"<b>{len(df):,}</b><br>Passengers",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=18, color=TEXT)
    )

    return style_chart(fig)


# Create the survival rate chart by sex
def survival_by_sex_chart(df):

    rates = (
        df.groupby("Sex")["Survived"]
        .mean()
        .mul(100)
        .reset_index()
    )

    rates.columns = ["Sex", "Survival Rate"]

    rates["Sex"] = rates["Sex"].str.capitalize()

    fig = px.bar(
        rates,
        x="Sex",
        y="Survival Rate",
        text="Survival Rate",
        color_discrete_sequence=[GOLD]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        xaxis_title=None,
        yaxis_title="Survival Rate (%)",
        bargap=0.55
    )

    fig.update_yaxes(
        range=[0, 100],
        ticksuffix="%"
    )

    return style_chart(fig)


# Create the survival rate chart by passenger class
def survival_by_class_chart(df):

    rates = (
        df.groupby("Pclass")["Survived"]
        .mean()
        .mul(100)
        .reset_index()
    )

    rates.columns = [
        "Passenger Class",
        "Survival Rate"
    ]

    rates["Passenger Class"] = rates[
        "Passenger Class"
    ].map({
        1: "First Class",
        2: "Second Class",
        3: "Third Class"
    })

    fig = px.bar(
        rates,
        x="Survival Rate",
        y="Passenger Class",
        orientation="h",
        text="Survival Rate",
        color_discrete_sequence=[GOLD]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        xaxis_title="Survival Rate (%)",
        yaxis_title=None,
        bargap=0.45
    )

    fig.update_xaxes(
        range=[0, 100],
        ticksuffix="%"
    )

    fig.update_yaxes(
        autorange="reversed"
    )

    return style_chart(fig)


# Create the passenger age distribution chart
def age_distribution_chart(df):

    age_data = df.dropna(subset=["Age"])

    fig = px.histogram(
        age_data,
        x="Age",
        nbins=20,
        color_discrete_sequence=[GOLD]
    )

    fig.update_layout(
        xaxis_title="Age (years)",
        yaxis_title="Number of Passengers",
        bargap=0.08
    )

    return style_chart(fig)


# Create the survival rate chart by embarkation port
def survival_by_port_chart(df):

    rates = (
        df.groupby("Embarked")["Survived"]
        .mean()
        .mul(100)
        .reset_index()
    )

    rates.columns = [
        "Embarkation Port",
        "Survival Rate"
    ]

    rates["Embarkation Port"] = rates[
        "Embarkation Port"
    ].map({
        "S": "Southampton",
        "C": "Cherbourg",
        "Q": "Queenstown"
    })

    fig = px.bar(
        rates,
        x="Embarkation Port",
        y="Survival Rate",
        text="Survival Rate",
        color_discrete_sequence=[GOLD]
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        xaxis_title=None,
        yaxis_title="Survival Rate (%)",
        bargap=0.55
    )

    fig.update_yaxes(
        range=[0, 100],
        ticksuffix="%"
    )

    return style_chart(fig)