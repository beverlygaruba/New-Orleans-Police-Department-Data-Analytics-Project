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