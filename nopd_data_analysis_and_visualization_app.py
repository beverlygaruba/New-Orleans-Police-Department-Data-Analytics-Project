import pandas as pd
import streamlit as st
import plotly.express as px


DATA_FILE = "nopd_calls_2026_clean.csv"
TARGET_MIN = 6.0  # City target: median emergency travel time
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
SHIFTS = ["Day (7am to 3pm)", "Evening (3pm to 11pm)", "Night (11pm to 7am)"]
DISTRICTS = [f"District {i}" for i in range(1, 9)]
WAIT_BANDS = ["Under 10 min", "10 to 30 min", "30 to 60 min", "1 to 2 hours", "Over 2 hours"]
SOURCE_COLORS = {"Public call": "#2E86AB", "Officer started": "#F28C38"}
MEASURES = {"response_min": "Total wait from call to arrival", "travel_min": "Drive from dispatch to arrival",
            "queue_min": "Wait for an officer to be sent"}
DATA_NOTE = "These figures show patterns in this data. They do not prove what causes them."


def export_police_dataset_from_csv(data_set_file_path):
    try:
        dataset = pd.read_csv(data_set_file_path, low_memory=False)
    except FileNotFoundError:
        st.error("File not found")
    else:
        return dataset

def preprocess_police_data(data):
    """The file is already cleaned: only de-duplicate, set types and align column names."""
    data = data.drop_duplicates().drop(columns=["priority", "initial_priority"])
    data = data.rename(columns={
        "time_create": "TimeCreate", "disposition": "Disposition", "police_district": "PoliceDistrict",
        "district_label": "district", "call_category": "category", "self_initiated": "source",
        "priority_code": "priority", "initial_priority_code": "initial_priority",
        "response_outlier": "is_outlier"})
    data["TimeCreate"] = pd.to_datetime(data["TimeCreate"], format="ISO8601")
    data["source"] = data["source"].replace("Officer-initiated", "Officer started")
    data["shift"] = pd.cut((data["hour"] - 7) % 24, [0, 8, 16, 24], right=False, labels=SHIFTS).astype(str)
    data["category"] = data["category"].str.replace("-", " ").str.replace("&", "and")
    data["type_text"] = data["type_text"].str.replace("-", " ").str.replace(":", " ")
    data["no_outcome"] = data["outcome_group"] == "No useful outcome"
    data["wait_band"] = pd.cut(data["queue_min"], [-0.1, 10, 30, 60, 120, 1440], labels=WAIT_BANDS)
    return data


@st.cache_data
def load_and_preprocess_police_data():
    raw = export_police_dataset_from_csv(DATA_FILE)
    return raw, preprocess_police_data(raw.copy())

def show_chart(fig, height=400):
    fig.update_layout(height=height, legend_title_text="")
    st.plotly_chart(fig)

def public_calls(data):
    return data[data["source"] == "Public call"]

def emergency_calls(data, definition="City (Code 2 at start and end)"):
    mask = data["priority"] == 2
    if definition.startswith("City"):
        mask &= data["initial_priority"] == 2
    return data[mask & (data["source"] == "Public call") & (data["PoliceDistrict"] != 0)]


def show_summary_metrics(data):
    public, emergency = public_calls(data), emergency_calls(data)
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total calls", f"{len(data):,}")
    col2.metric("From the public", f"{len(public) / len(data):.1%}")
    col3.metric("Typical emergency drive time", f"{emergency['travel_min'].median():.1f} min")
    col4.metric("Public calls with no useful result", f"{public['no_outcome'].mean():.1%}")

def show_map_and_top_types(data):
    left, right = st.columns([3, 2])
    with left:
        points = data[~data["coord_imputed"]]
        points = points.sample(min(len(points), 40000), random_state=1)
        fig = px.density_map(points, lat="lat", lon="lon", radius=4, zoom=9.5, map_style="carto-positron",
                             center={"lat": 30.0, "lon": -90.02}, title="Where calls happen")
        fig.update_coloraxes(showscale=False)
        show_chart(fig, 460)
        st.caption("Brighter areas had more calls. The map uses a sample of 40,000 calls and includes "
                   "work that officers started.")
    with right:
        st.markdown("**10 most common call types**")
        top = data["type_text"].value_counts().head(10).rename_axis("Call type").reset_index(name="Calls")
        top["Share"] = (top["Calls"] / len(data)).map("{:.1%}".format)
        st.dataframe(top, hide_index=True)

def show_data_preparation(data):
    steps = [
        ("Dates and times were saved as plain text", "Turned into proper dates and times"),
        ("23 records were only system tests", "Removed them"),
        ("Priority codes such as 2C held two pieces of information", "Split them into a number and a letter"),
        ("There were 212 different call types", "Grouped them into 10 simple categories"),
        ("About 4,800 rows had no zip code", "Used the most common zip code for that patrol area"),
        (f"{data['coord_imputed'].sum():,} rows had no usable map location", "Left them off the map"),
        ("Some calls had no dispatch or arrival time", "Left them blank instead of guessing"),
        ("Some times were negative or longer than a day", "Treated them as missing"),
        ("A few waits were unusually long", "Marked them and tested the results without them"),
    ]
    st.table(pd.DataFrame(steps, columns=["What was wrong", "What we did"]))



def show_overview_page():
    st.subheader("Data overview")
    _, data = load_and_preprocess_police_data()
    st.write(
        "This dashboard looks at calls handled by the New Orleans Police Department. We treat residents as "
        "customers and ask how well the service meets their needs. When are they calling most? How quickly do "
        "officers reach emergencies? How often does a call lead nowhere? Are officers patrolling where residents "
        "need them?\n\n"
        f"The data runs from {data['TimeCreate'].min():%d %B} to {data['TimeCreate'].max():%d %B %Y}. Each row is "
        "one call from the public or one activity that an officer started.")
    show_summary_metrics(data)
    st.caption(DATA_NOTE)

    with st.expander("Calls at a glance", expanded=True):
        left, right = st.columns(2)
        with left:
            monthly = data.groupby(["month", "month_name", "source"]).size().reset_index(name="Calls")
            days = data.groupby("month")["TimeCreate"].apply(lambda s: s.dt.date.nunique())
            monthly["per_day"] = monthly["Calls"] / monthly["month"].map(days)
            show_chart(px.line(monthly, x="month_name", y="per_day", color="source", markers=True,
                               color_discrete_map=SOURCE_COLORS, title="Average calls a day in each month",
                               labels={"month_name": "Month", "per_day": "Calls a day", "source": "Started by"}))
        with right:
            counts = data["category"].value_counts().sort_values()
            show_chart(px.bar(x=counts.values, y=counts.index, orientation="h", title="What the calls are about",
                              labels={"x": "Calls", "y": ""}))
        st.caption("We compare daily averages because October is not a full month.")

    with st.expander("Map and the 10 most common call types", expanded=True):
        show_map_and_top_types(data)

    with st.expander("How we prepared the data", expanded=True):
        show_data_preparation(data)



def build_and_display_police_data_app():
    st.set_page_config(page_title="NOPD Calls for Service 2026", layout="wide")
    pages = st.navigation([
        st.Page(show_overview_page, title="Data overview"),
    ])
    pages.run()


if __name__ == "__main__":
    build_and_display_police_data_app()