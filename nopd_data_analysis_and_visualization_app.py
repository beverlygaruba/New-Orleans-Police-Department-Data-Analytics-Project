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


def show_demand_question(data):
    st.subheader("When do residents call the most?")
    day = st.selectbox("Choose a day", ["All days"] + WEEKDAYS)
    public = public_calls(data)
    if day != "All days":
        public = public[public["weekday"] == day]
    hourly = public.groupby("hour").size() / public["TimeCreate"].dt.date.nunique()
    clock = [f"{h % 12 or 12}{'am' if h < 12 else 'pm'}" for h in hourly.index]
    show_chart(px.bar(x=clock, y=hourly.values, title="Average public calls in each hour",
                      labels={"x": "Time of day", "y": "Calls"}))
    shares = public["shift"].value_counts(normalize=True).reindex(SHIFTS)
    for column, shift in zip(st.columns(3), SHIFTS):
        column.metric(shift, f"{shares[shift]:.1%}")
    st.caption(f"The busiest hour starts at {clock[hourly.values.argmax()]} and the quietest at "
               f"{clock[hourly.values.argmin()]}. Staff rotas should follow this pattern.")


def show_response_question(data):
    st.subheader("Which districts wait longest for help in an emergency?")
    measure = st.selectbox("Which time do you want to see?", list(MEASURES), index=1, format_func=MEASURES.get)
    emergency = emergency_calls(data)
    medians = emergency.groupby("district")[measure].median().reindex(DISTRICTS)
    fig = px.bar(x=medians.index, y=medians.values, text=medians.round(1).values,
                 title=f"Typical minutes for {MEASURES[measure].lower()}", labels={"x": "", "y": "Minutes"})
    if measure == "travel_min":
        fig.add_hline(y=TARGET_MIN, line_dash="dash", annotation_text="City goal of 6 minutes")
    show_chart(fig)
    st.caption(f"Across the city the typical time is {emergency[measure].median():.1f} minutes. "
               f"{medians.idxmax()} is slowest at {medians.max():.1f} and {medians.idxmin()} is fastest at "
               f"{medians.min():.1f}.")


def show_outcome_question(data):
    st.subheader("Do long waits mean people are gone when officers arrive?")
    public = public_calls(data)
    category = st.selectbox("Type of call", ["All types"] + sorted(public["category"].unique()))
    if category != "All types":
        public = public[public["category"] == category]
    priority = st.selectbox("Priority", ["All priorities", "0 Handled another way", "1 Routine", "2 Emergency"])
    if priority != "All priorities":
        public = public[public["priority"] == int(priority[0])]
    goa = public.groupby("wait_band", observed=False)["Disposition"].agg(
        rate=lambda s: (s == "GOA").mean() * 100, calls="size").reset_index()
    show_chart(px.bar(goa, x="wait_band", y="rate", text=goa["rate"].round(1), hover_data=["calls"],
                      title="How often the caller had already left",
                      labels={"wait_band": "Wait before an officer was sent", "rate": "Percent", "calls": "Calls"}))
    st.caption(f"{public['no_outcome'].mean():.1%} of these calls had no useful result. This means the person had "
               "left, or the call was repeated, cancelled or found to be untrue. Calls with no officer sent are "
               "not in the chart.")


def show_alignment_question(data):
    st.subheader("Are officers working where residents call from?")
    assigned = data[data["PoliceDistrict"] != 0]
    share = pd.crosstab(assigned["district"], assigned["source"], normalize="columns") * 100
    long = share.reset_index().melt(id_vars="district", value_name="share")
    show_chart(px.bar(long, x="district", y="share", color="source", barmode="group",
                      color_discrete_map=SOURCE_COLORS, title="Each district's share of the city total",
                      labels={"district": "", "share": "Percent", "source": "Started by"}))
    gap = share["Officer started"] - share["Public call"]
    st.caption(f"{gap.idxmin()} gets much less officer started work than its share of public calls. "
               f"{gap.idxmax()} gets much more.")




def show_visualization_page():
    st.subheader("Interactive visualisation")
    _, data = load_and_preprocess_police_data()
    show_demand_question(data)
    st.caption("")
    st.caption("")
    show_response_question(data)
    st.caption("")
    st.caption("")
    show_outcome_question(data)
    st.caption("")
    st.caption("")
    show_alignment_question(data)


def build_sensitivity_table(data):
    city = "City (Code 2 at start and end)"
    scenarios = [("Our main method", "travel_min", "median", False, city),
                 ("Using the average instead", "travel_min", "mean", False, city),
                 ("Leaving out very long waits", "travel_min", "median", True, city),
                 ("Counting any call that ended as an emergency", "travel_min", "median", False, "Broad"),
                 ("Timing from the call, not from dispatch", "response_min", "median", False, city)]
    rows = []
    for name, *settings in scenarios:
        districts, overall = district_scenario(data, *settings)
        rows.append({"What we changed": name, "City minutes": f"{overall:.2f}",
                     "Two slowest districts": " and ".join(districts.nlargest(2).index),
                     "Fastest district": districts.idxmin()})
    return pd.DataFrame(rows)



def district_scenario(data, measure, statistic, remove_outliers, definition):
    emergency = emergency_calls(data, definition)
    if remove_outliers:
        emergency = emergency[~emergency["is_outlier"]]
    return emergency.groupby("district")[measure].agg(statistic), emergency[measure].agg(statistic)


def show_sensitivity_page():
    st.subheader("Sensitivity analysis")
    _, data = load_and_preprocess_police_data()
    st.write("Here we check whether our answers still hold when we measure things differently.")
    st.dataframe(build_sensitivity_table(data), hide_index=True)
    st.caption("")
    st.caption("")
    col1, col2 = st.columns(2)


    st.caption("")
    st.caption("")

    measure = col1.selectbox("Time to measure", list(MEASURES), index=1, format_func=MEASURES.get)
    statistic = col2.selectbox("Summary", ["median", "mean"],
                               format_func={"median": "Middle value", "mean": "Average"}.get)
    definition = col1.selectbox("What counts as an emergency",
                                ["City (Code 2 at start and end)", "Code 2 at end only"])
    remove = col2.selectbox("Very long waits", ["Keep them", "Leave them out"]) == "Leave them out"
    base, _ = district_scenario(data, measure, "median", False, "City (Code 2 at start and end)")
    test, overall = district_scenario(data, measure, statistic, remove, definition)
    both = pd.DataFrame({"Main method": base, "Your choice": test}).reindex(DISTRICTS)
    show_chart(px.bar(both, barmode="group", title="Main method compared with your choice",
                      labels={"district": "", "value": "Minutes", "variable": "Method"}))


DECISION_LOG = pd.DataFrame([
    ["Almost 4 in 10 records were started by officers, not residents.", "Measured waiting times for residents only.",
     "It shows what people actually experience."],
    ["The city drive time was only just over the goal.", "Looked at each district.",
     "Districts 3 and 7 were well over it."],
    ["District 7 waits longest but District 3 has the longest drive.", "Separated waiting for an officer from driving.",
     "The two problems need different fixes."],
    ["Longer waits went with more people leaving.", "Checked each priority level.",
     "Emergencies showed the opposite."],
    ["A few very long waits pushed the average up.", "Used the middle value and also tested the average.",
     "The middle value is a fairer picture."],
    ["October was not complete.", "Compared calls a day.", "It avoids a false drop."],
    ["Busy districts wait longer for a free officer but do not have longer drives.", "Compared both with call numbers.",
     "More calls do not explain long drives."],
    ["One bad month could explain the district results.", "Checked every month.",
     "District 3 was in the slowest two all 10 months and District 7 in 8."],
    ["Disturbance calls often lead nowhere.", "Left them out and checked again.", "The waiting pattern stayed."],
], columns=["What I found", "What I changed", "Why it mattered"])


def show_decision_log_page():
    st.subheader("Decision log")
    st.table(DECISION_LOG)

def show_answer(before, after, changed, meaning):
    st.markdown(f"**What we thought before the test.** {before}")
    st.markdown(f"**What the test shows.** {after}")
    st.info(f"**Does our conclusion change? {changed}.** {meaning}")


def show_night_challenge(data):
    st.markdown("**Management says** slow emergency response is a night time problem in one district, so more "
                "night officers there will fix it.")
    district = st.selectbox("Choose a district to test", DISTRICTS, index=6)
    emergency = emergency_calls(data)
    city = emergency.groupby("district")["response_min"].median()
    table = pd.DataFrame({
        district: emergency[emergency["district"] == district].groupby("shift")["response_min"].median(),
        "Whole city": emergency.groupby("shift")["response_min"].median()}).reindex(SHIFTS)
    show_chart(px.bar(table, barmode="group", title="Typical total wait in an emergency by shift",
                      labels={"shift": "", "value": "Minutes", "variable": ""}))
    slowest = table[district].idxmax()
    name = slowest.split(" (")[0].lower()
    night = slowest.startswith("Night")
    rank = city.rank(ascending=False)[district]
    show_answer(
        f"{district} ranks {rank:.0f} of 8 for waiting time, where 1 is slowest.",
        f"Its slowest shift is the {name} shift at {table[district].max():.1f} minutes. At night it is "
        f"{table[district].iloc[2]:.1f} minutes.",
        "Yes" if night else "No",
        "Night cover is a sensible place to start." if night else
        "Adding only night officers would miss the slowest part of the day.")


def show_growth_challenge(data):
    st.markdown("**Management says** the growth in work started by officers comes from one district.")
    excluded = st.selectbox("Choose a district to leave out", DISTRICTS, index=2)
    officer = data[(data["source"] == "Officer started") & data["month_name"].isin(["Feb", "Aug"])]

    def daily(calls):
        return (calls.groupby("month_name").size() / pd.Series({"Feb": 28, "Aug": 31})).reindex(["Feb", "Aug"])

    table = pd.DataFrame({"All districts": daily(officer),
                          f"Without {excluded}": daily(officer[officer["district"] != excluded])})
    show_chart(px.bar(table, barmode="group", title="Officer started work each day",
                      labels={"index": "", "value": "Calls a day", "variable": ""}))
    growth = table.loc["Aug"] / table.loc["Feb"] - 1
    driven = growth.iloc[1] < growth.iloc[0] / 2
    show_answer(
        f"This work grew by {growth.iloc[0]:.1%} from February to August.",
        f"Without {excluded} it grew by {growth.iloc[1]:.1%}.",
        "Yes" if driven else "No",
        f"{excluded} explains most of the growth." if driven else
        f"The growth remains without {excluded}, so it is not the only reason.")


def show_target_challenge(data):
    st.markdown("**Management says** fixing Districts 3 and 7 will be enough to meet the city goal of 6 minutes.")
    saved = st.selectbox("Choose the minutes saved on each emergency drive there", [0.5, 1.0, 1.5, 2.0, 3.0],
                         index=1)
    emergency = emergency_calls(data).dropna(subset=["travel_min"])
    travel = emergency["travel_min"] - saved * emergency["district"].isin(["District 3", "District 7"])
    col1, col2 = st.columns(2)
    col1.metric("Typical city drive now", f"{emergency['travel_min'].median():.2f} min")
    col2.metric("Typical city drive after the change", f"{travel.median():.2f} min")
    met = travel.median() <= TARGET_MIN
    show_answer(
        "The city misses the goal today.",
        f"Saving {saved} minutes gives {travel.median():.2f} minutes, and {(travel <= TARGET_MIN).mean():.1%} of "
        "emergencies are reached within 6 minutes.",
        "Yes" if met else "No",
        ("The city would meet the goal" if met else "The city would still miss the goal")
        + ". This is a what if test and the data cannot show that the saving is possible.")


def show_challenge_page():
    st.subheader("Executive challenge")
    _, data = load_and_preprocess_police_data()
    question = st.selectbox("Choose a question from management", list(CHALLENGES))
    CHALLENGES[question](data)


CHALLENGES = {
    "Is one district slow mainly at night?": show_night_challenge,
    "Is one district behind the growth in officer started work?": show_growth_challenge,
    "Would faster drives in Districts 3 and 7 meet the city goal?": show_target_challenge,
}

def build_and_display_police_data_app():
    st.set_page_config(page_title="NOPD Calls for Service 2026", layout="wide")
    pages = st.navigation([
        st.Page(show_overview_page, title="Data overview"),
        st.Page(show_visualization_page, title="Interactive visualisation"),
        st.Page(show_sensitivity_page, title="Sensitivity analysis"),
        st.Page(show_decision_log_page, title="Decision log"),
        st.Page(show_challenge_page, title="Executive challenge"),
    ])
    pages.run()

if __name__ == "__main__":
    build_and_display_police_data_app()