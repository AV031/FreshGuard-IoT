
"""
FreshGuard IoT — responsive Streamlit web application

Install:
    python -m pip install streamlit pandas

Run from the project directory:
    python -m streamlit run freshguard_app.py

This prototype uses an explainable, configurable environmental exposure-risk
score. Camera images are stored as visual inspection records only; no
image-based freshness or remaining-shelf-life prediction is claimed.

Default produce ranges are demonstration settings, not validated food-safety
limits. Verify them against credible produce-specific references before use.
"""

import json
import uuid
import shutil
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------------------

# Always use the directory containing this Python file, not the terminal's
# current working directory. This prevents accidental nested data folders.
APP_DIR = Path(__file__).resolve().parent
BATCH_FILE = APP_DIR / "batches.json"
READING_FILE = APP_DIR / "readings.csv"
INSPECTION_FILE = APP_DIR / "inspections.json"
RANGE_FILE = APP_DIR / "reference_ranges.json"
IMAGE_DIR = APP_DIR / "inspection_images"
MODEL_DIR = APP_DIR / "models"

APP_DIR.mkdir(parents=True, exist_ok=True)
IMAGE_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Migrate data created by the earlier relative-path version, if present.
OLD_DATA_DIR = APP_DIR / "freshguard_data"


def migrate_old_file(filename):
    old_path = OLD_DATA_DIR / filename
    new_path = APP_DIR / filename
    if old_path.exists() and not new_path.exists():
        try:
            shutil.copy2(old_path, new_path)
        except OSError:
            pass


for old_filename in ("batches.json", "readings.csv", "inspections.json",
                     "reference_ranges.json"):
    migrate_old_file(old_filename)

OLD_IMAGE_DIR = OLD_DATA_DIR / "inspection_images"
if OLD_IMAGE_DIR.exists():
    for old_image in OLD_IMAGE_DIR.iterdir():
        if old_image.is_file():
            destination = IMAGE_DIR / old_image.name
            if not destination.exists():
                try:
                    shutil.copy2(old_image, destination)
                except OSError:
                    pass

# ---------------------------------------------------------------------
# 2. DEFAULT REFERENCE RANGES — DEMONSTRATION ONLY
# ---------------------------------------------------------------------

DEFAULT_RANGES = {
    "Tomato":   {"temp_min": 10.0, "temp_max": 22.0, "rh_min": 85.0, "rh_max": 95.0},
    "Potato":   {"temp_min": 4.0,  "temp_max": 15.0, "rh_min": 85.0, "rh_max": 95.0},
    "Onion":    {"temp_min": 0.0,  "temp_max": 15.0, "rh_min": 60.0, "rh_max": 75.0},
    "Apple":    {"temp_min": 0.0,  "temp_max": 4.0,  "rh_min": 90.0, "rh_max": 95.0},
    "Banana":   {"temp_min": 13.0, "temp_max": 18.0, "rh_min": 85.0, "rh_max": 95.0},
    "Mango":    {"temp_min": 10.0, "temp_max": 13.0, "rh_min": 85.0, "rh_max": 95.0},
    "Grapes":   {"temp_min": 0.0,  "temp_max": 4.0,  "rh_min": 90.0, "rh_max": 95.0},
    "Carrot":   {"temp_min": 0.0,  "temp_max": 4.0,  "rh_min": 90.0, "rh_max": 98.0},
    "Cucumber": {"temp_min": 10.0, "temp_max": 13.0, "rh_min": 90.0, "rh_max": 95.0},
    "Spinach":  {"temp_min": 0.0,  "temp_max": 4.0,  "rh_min": 90.0, "rh_max": 98.0},
}

# ---------------------------------------------------------------------
# 3. PAGE CONFIGURATION AND STYLING
# ---------------------------------------------------------------------

st.set_page_config(
    page_title="FreshGuard IoT",
    page_icon="🥬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f4f7f5; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1450px; }
.hero {
    background: linear-gradient(120deg,#103d35,#176b53);
    padding: 25px 28px; border-radius: 18px; color: white; margin-bottom: 20px;
}
.hero h1 { color: white !important; margin: 0; font-size: clamp(1.7rem,4vw,2.5rem); }
.hero p { color: #d9eee5 !important; margin: 7px 0 0 0; }
.risk-low { background:#e5f6e9; color:#176b35; padding:6px 11px; border-radius:20px; font-weight:700; }
.risk-medium { background:#fff2d7; color:#8b5700; padding:6px 11px; border-radius:20px; font-weight:700; }
.risk-high { background:#fde5e5; color:#a52222; padding:6px 11px; border-radius:20px; font-weight:700; }
.small-note { color:#64736b; font-size:.85rem; }
div[data-testid="stMetric"] {
    background:white; padding:12px; border-radius:12px;
    border:1px solid #dce8df; color:#18352d;
}
[data-testid="stAppViewContainer"], [data-testid="stMain"],
[data-testid="stSidebar"] { color:#18352d !important; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"] p,
[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"] {
    color:#18352d !important;
}
[data-testid="stSidebar"] { background:#eaf1ed; }
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p { color:#18352d !important; }
input, textarea { color:#18352d !important; }
.stButton>button { border-radius:10px; font-weight:600; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# 4. JSON / CSV STORAGE HELPERS
# ---------------------------------------------------------------------

def read_json(path, default):
    try:
        if path.exists():
            with path.open("r", encoding="utf-8") as file:
                data = json.load(file)
                return data
    except (OSError, json.JSONDecodeError):
        st.warning(f"Could not read {path.name}. A default dataset will be used.")
    return default


def write_json(path, data):
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False, default=str)
    temporary_path.replace(path)


def load_ranges():
    saved = read_json(RANGE_FILE, None)
    if not isinstance(saved, dict):
        return {name: values.copy() for name, values in DEFAULT_RANGES.items()}

    merged = {name: values.copy() for name, values in DEFAULT_RANGES.items()}
    for name, values in saved.items():
        if isinstance(values, dict):
            merged[name] = values
    return merged


def load_readings():
    columns = ["timestamp", "batch_id", "temperature", "humidity", "source", "valid"]
    if READING_FILE.exists():
        try:
            df = pd.read_csv(READING_FILE)
            for column in columns:
                if column not in df.columns:
                    df[column] = None
            return df[columns]
        except (OSError, pd.errors.ParserError, UnicodeDecodeError):
            st.warning("Could not read readings.csv. Showing an empty reading table.")
    return pd.DataFrame(columns=columns)


def save_reading(batch_id, temperature, humidity, source="Manual", timestamp=None):
    timestamp = timestamp or datetime.now().isoformat(timespec="seconds")
    valid = (
        temperature is not None
        and humidity is not None
        and -20 <= float(temperature) <= 80
        and 0 <= float(humidity) <= 100
    )
    row = {
        "timestamp": timestamp,
        "batch_id": batch_id,
        "temperature": temperature,
        "humidity": humidity,
        "source": source,
        "valid": bool(valid),
    }
    df = load_readings()
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(READING_FILE, index=False)
    return valid


def get_batch_readings(batch_id):
    df = load_readings()
    if df.empty:
        return df
    df = df[df["batch_id"].astype(str) == str(batch_id)].copy()
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df["temperature"] = pd.to_numeric(df["temperature"], errors="coerce")
    df["humidity"] = pd.to_numeric(df["humidity"], errors="coerce")
    df["valid"] = df["valid"].astype(str).str.lower().isin(["true", "1"])
    return df.sort_values("timestamp")


# ---------------------------------------------------------------------
# 5. ENVIRONMENTAL EXPOSURE-RISK MODEL
# ---------------------------------------------------------------------

def assess_risk(batch, ranges):
    """Explainable demonstration score based on recorded environment readings."""
    df = get_batch_readings(batch["batch_id"])

    if df.empty:
        return {
            "level": "Low",
            "score": 0,
            "reasons": ["No sensor readings recorded yet."],
            "action": "Start monitoring this batch.",
            "exposure_hours": 0,
            "valid_count": 0,
            "fault_count": 0,
        }

    valid_df = df[
        df["valid"] & df["temperature"].notna() & df["humidity"].notna()
    ].copy()
    fault_count = len(df) - len(valid_df)
    reasons = []
    exposure_hours = 0.0
    excursion_count = 0
    r = ranges.get(batch["produce"], DEFAULT_RANGES["Tomato"])

    valid_df = valid_df.sort_values("timestamp")
    records = valid_df.to_dict("records")

    for index, record in enumerate(records):
        temp = float(record["temperature"])
        rh = float(record["humidity"])
        temp_bad = not (r["temp_min"] <= temp <= r["temp_max"])
        rh_bad = not (r["rh_min"] <= rh <= r["rh_max"])

        if temp_bad or rh_bad:
            excursion_count += 1
            if temp_bad:
                reasons.append(
                    f"Temperature {temp:.1f}°C outside configured range "
                    f"{r['temp_min']:.1f}–{r['temp_max']:.1f}°C."
                )
            if rh_bad:
                reasons.append(
                    f"Relative humidity {rh:.1f}% outside configured range "
                    f"{r['rh_min']:.1f}–{r['rh_max']:.1f}%."
                )

            if index > 0:
                previous = pd.to_datetime(records[index - 1]["timestamp"])
                current = pd.to_datetime(record["timestamp"])
                gap = max(
                    0.0,
                    min((current - previous).total_seconds() / 3600, 24.0),
                )
                exposure_hours += gap

    score = min(
        100,
        int(exposure_hours * 8 + max(0, excursion_count - 1) * 8),
    )

    if fault_count:
        reasons.append(f"{fault_count} missing or implausible reading(s) were flagged.")
    if not reasons:
        reasons = ["Recorded readings are within the configured reference ranges."]

    if score >= 55 or exposure_hours >= 6:
        level = "High"
        action = "Inspect this batch immediately and review its storage conditions."
    elif score >= 16 or excursion_count >= 2:
        level = "Medium"
        action = "Inspect this batch soon and consider protective handling."
    else:
        level = "Low"
        action = "Continue monitoring and maintain suitable storage conditions."

    if fault_count and valid_df.empty:
        level = "Medium"
        action = "Check the sensor/data source before relying on this assessment."

    return {
        "level": level,
        "score": score,
        "reasons": list(dict.fromkeys(reasons)),
        "action": action,
        "exposure_hours": round(exposure_hours, 2),
        "valid_count": len(valid_df),
        "fault_count": fault_count,
    }


def risk_badge(level):
    css = {
        "Low": "risk-low",
        "Medium": "risk-medium",
        "High": "risk-high",
    }.get(level, "risk-medium")
    return f'<span class="{css}">{level} Risk</span>'


# ---------------------------------------------------------------------
# 6. LOAD APPLICATION DATA
# ---------------------------------------------------------------------

batches = read_json(BATCH_FILE, [])
inspections = read_json(INSPECTION_FILE, [])

if not isinstance(batches, list):
    batches = []
if not isinstance(inspections, list):
    inspections = []

if "ranges" not in st.session_state:
    st.session_state.ranges = load_ranges()

# ---------------------------------------------------------------------
# 7. SIDEBAR NAVIGATION AND HEADER
# ---------------------------------------------------------------------

st.sidebar.markdown("## 🥬 FreshGuard IoT")
st.sidebar.caption("Spoilage-risk early-warning system")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Register Batch",
        "Camera Inspection",
        "Sensor Monitoring",
        "Alerts & History",
        "Test Scenarios",
        "Reference Settings",
        "Export Data",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Simulation-first prototype • CSV / JSON local storage")
st.sidebar.info(
    "Risk estimates environmental exposure. It does not certify freshness "
    "or food safety."
)

st.markdown("""
<div class="hero">
    <h1>🥬 FreshGuard IoT</h1>
    <p>Smart environmental monitoring and explainable spoilage-risk alerts
    for fresh-produce vendors.</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------
# 8. DASHBOARD
# ---------------------------------------------------------------------

if page == "Dashboard":
    results = [(batch, assess_risk(batch, st.session_state.ranges)) for batch in batches]
    low = sum(result["level"] == "Low" for _, result in results)
    medium = sum(result["level"] == "Medium" for _, result in results)
    high = sum(result["level"] == "High" for _, result in results)
    total_readings = len(load_readings())

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Registered batches", len(batches))
    col2.metric("Low risk", low)
    col3.metric("Medium risk", medium)
    col4.metric("High risk", high)

    st.subheader("Batch monitoring overview")
    if not results:
        st.info("No batches registered. Open Register Batch to add your first produce batch.")
    else:
        for batch, result in results:
            with st.container(border=True):
                left, middle, right = st.columns([2, 1, 2])
                left.markdown(f"**{batch['produce']}** · Batch `{batch['batch_id']}`")
                left.caption(
                    f"Quantity: {batch['quantity']} {batch['unit']} · "
                    f"Added: {batch['entry_time']}"
                )
                middle.markdown(
                    risk_badge(result["level"]), unsafe_allow_html=True
                )
                middle.caption(f"Exposure score: {result['score']}/100")
                right.write(result["action"])
                with st.expander("Why this risk level?"):
                    for reason in result["reasons"]:
                        st.write("• " + reason)

    st.subheader("Risk distribution")
    if batches:
        chart_df = pd.DataFrame({
            "Risk level": ["Low", "Medium", "High"],
            "Batches": [low, medium, high],
        }).set_index("Risk level")
        st.bar_chart(chart_df)
    st.caption(f"Total sensor records stored: {total_readings}")

# ---------------------------------------------------------------------
# 9. REGISTER BATCH
# ---------------------------------------------------------------------

elif page == "Register Batch":
    st.subheader("Register a produce batch")

    with st.form("register_batch", clear_on_submit=True):
        col1, col2 = st.columns(2)
        produce = col1.selectbox(
            "Produce type", list(st.session_state.ranges.keys())
        )
        quantity = col2.number_input(
            "Quantity", min_value=0.1, value=10.0, step=0.5
        )
        unit = col2.selectbox("Unit", ["kg", "crates", "boxes", "pieces"])
        notes = st.text_area(
            "Batch notes (optional)",
            placeholder="Supplier, storage location, visual notes...",
        )
        submitted = st.form_submit_button(
            "＋ Register batch", use_container_width=True
        )

        if submitted:
            batch_id = "FG-" + uuid.uuid4().hex[:8].upper()
            batches.append({
                "batch_id": batch_id,
                "produce": produce,
                "quantity": quantity,
                "unit": unit,
                "entry_time": datetime.now().isoformat(timespec="seconds"),
                "notes": notes,
            })
            write_json(BATCH_FILE, batches)
            st.success(f"Batch registered successfully: {batch_id}")
            st.rerun()

    st.divider()
    st.subheader("Existing batches")
    if batches:
        st.dataframe(
            pd.DataFrame(batches),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No batches yet.")

# ---------------------------------------------------------------------
# 10. CAMERA INSPECTION
# ---------------------------------------------------------------------

elif page == "Camera Inspection":
    st.subheader("Camera-based visual inspection record")
    st.warning(
        "Images are saved for human visual inspection. This version does not "
        "use an image model to determine freshness or remaining shelf life."
    )

    if not batches:
        st.info("Register a batch before adding an inspection.")
    else:
        selected_id = st.selectbox(
            "Select batch",
            [batch["batch_id"] for batch in batches],
            format_func=lambda value: (
                f"{value} — "
                f"{next(batch['produce'] for batch in batches if batch['batch_id'] == value)}"
            ),
        )

        st.markdown("#### Capture using device camera")
        camera_image = st.camera_input("Take a photograph of the produce")

        st.markdown("#### Or upload an image")
        uploaded_image = st.file_uploader(
            "Upload produce photograph",
            type=["jpg", "jpeg", "png", "webp"],
        )

        image_file = camera_image if camera_image is not None else uploaded_image

        if image_file is not None:
            st.image(
                image_file,
                caption="Inspection image",
                use_container_width=True,
            )
            col1, col2 = st.columns(2)
            visual_status = col1.selectbox(
                "Observed visual condition",
                [
                    "Looks normal",
                    "Minor visible damage",
                    "Soft / wrinkled",
                    "Visible mould / decay",
                    "Uncertain",
                ],
            )
            inspector_notes = col2.text_input(
                "Inspection notes",
                placeholder="Describe visible observations",
            )

            if st.button("Save inspection record", type="primary"):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                extension = Path(
                    getattr(image_file, "name", "camera.jpg")
                ).suffix.lower()
                if extension not in [".jpg", ".jpeg", ".png", ".webp"]:
                    extension = ".jpg"

                image_path = IMAGE_DIR / (
                    f"{selected_id}_{stamp}_{uuid.uuid4().hex[:4]}{extension}"
                )
                image_path.write_bytes(image_file.getvalue())

                inspections.append({
                    "inspection_id": str(uuid.uuid4())[:8],
                    "batch_id": selected_id,
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "observed_condition": visual_status,
                    "notes": inspector_notes,
                    "image_path": str(image_path),
                })
                write_json(INSPECTION_FILE, inspections)
                st.success("Visual inspection saved.")
                st.rerun()

    st.divider()
    st.subheader("Previous inspection records")
    if inspections:
        for item in reversed(inspections[-20:]):
            st.write(
                f"**{item.get('batch_id', 'Unknown batch')}** · "
                f"{item.get('timestamp', '')} · "
                f"{item.get('observed_condition', '')}"
            )
            if item.get("notes"):
                st.caption(item["notes"])
            image_path = Path(item.get("image_path", ""))
            if image_path.is_file():
                with st.expander("View saved image"):
                    st.image(str(image_path), use_container_width=True)
    else:
        st.caption("No visual inspections recorded.")

# ---------------------------------------------------------------------
# 11. SENSOR MONITORING
# ---------------------------------------------------------------------

elif page == "Sensor Monitoring":
    st.subheader("Temperature and relative-humidity monitoring")

    if not batches:
        st.info("Register a batch first.")
    else:
        batch_id = st.selectbox(
            "Choose batch",
            [batch["batch_id"] for batch in batches],
            format_func=lambda value: (
                f"{value} — "
                f"{next(batch['produce'] for batch in batches if batch['batch_id'] == value)}"
            ),
        )

        col1, col2 = st.columns(2)
        temperature = col1.number_input(
            "Temperature (°C)",
            min_value=-50.0,
            max_value=100.0,
            value=20.0,
            step=0.5,
        )
        humidity = col2.number_input(
            "Relative humidity (%)",
            min_value=-10.0,
            max_value=150.0,
            value=70.0,
            step=1.0,
        )

        if st.button(
            "Save sensor reading",
            type="primary",
            use_container_width=True,
        ):
            valid = save_reading(batch_id, temperature, humidity, "Manual")
            if valid:
                st.success("Reading recorded.")
            else:
                st.error("Implausible sensor value flagged as a data-quality fault.")
            st.rerun()

        st.markdown("#### Generate simulated sensor reading")
        sim_col1, sim_col2 = st.columns(2)
        sim_temp = sim_col1.slider(
            "Simulated temperature (°C)", -5.0, 45.0, 22.0, 0.5
        )
        sim_rh = sim_col2.slider(
            "Simulated relative humidity (%)", 10.0, 100.0, 70.0, 1.0
        )

        if st.button("＋ Add simulated reading"):
            save_reading(batch_id, sim_temp, sim_rh, "Python simulation")
            st.success("Simulated reading added.")
            st.rerun()

        df = get_batch_readings(batch_id)
        st.divider()
        st.subheader("Reading history")

        if not df.empty:
            st.dataframe(
                df.sort_values("timestamp", ascending=False),
                use_container_width=True,
                hide_index=True,
            )
            chart = df[df["valid"]].set_index("timestamp")[
                ["temperature", "humidity"]
            ]
            if not chart.empty:
                st.line_chart(chart)

            batch = next(
                item for item in batches if item["batch_id"] == batch_id
            )
            result = assess_risk(batch, st.session_state.ranges)
            st.markdown(
                f"### Current assessment: {risk_badge(result['level'])}",
                unsafe_allow_html=True,
            )
            st.write(f"**Exposure score:** {result['score']}/100")
            st.write(
                f"**Estimated adverse exposure duration:** "
                f"{result['exposure_hours']} hours"
            )
            st.write(f"**Recommended action:** {result['action']}")
            for reason in result["reasons"]:
                st.write("• " + reason)
        else:
            st.info("No readings for this batch yet.")

# ---------------------------------------------------------------------
# 12. ALERTS AND HISTORY
# ---------------------------------------------------------------------

elif page == "Alerts & History":
    st.subheader("Explainable alerts")

    if not batches:
        st.info("No batches registered.")
    else:
        for batch in batches:
            result = assess_risk(batch, st.session_state.ranges)
            with st.container(border=True):
                st.markdown(
                    f"**{batch['produce']} — {batch['batch_id']}**"
                )
                st.markdown(
                    risk_badge(result["level"]),
                    unsafe_allow_html=True,
                )
                st.write("**Contributing factors**")
                for reason in result["reasons"]:
                    st.write("• " + reason)
                st.info("Recommended next step: " + result["action"])

    st.divider()
    st.subheader("Raw sensor history")
    readings = load_readings()
    if not readings.empty:
        st.dataframe(
            readings.sort_values("timestamp", ascending=False),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.caption("No sensor records available.")

# ---------------------------------------------------------------------
# 13. TEST SCENARIOS
# ---------------------------------------------------------------------

elif page == "Test Scenarios":
    st.subheader("Planned experimental scenarios")
    st.write(
        "Select a scenario to add controlled readings to a batch and "
        "demonstrate the report's test plan."
    )

    if not batches:
        st.info("Register a batch first.")
    else:
        batch_id = st.selectbox(
            "Test batch", [batch["batch_id"] for batch in batches]
        )
        scenario = st.selectbox(
            "Scenario",
            [
                "A. Normal conditions",
                "B. Short excursion",
                "C. Prolonged excursion",
                "D. Sensor fault",
            ],
        )

        batch = next(item for item in batches if item["batch_id"] == batch_id)
        r = st.session_state.ranges[batch["produce"]]
        mid_temp = (r["temp_min"] + r["temp_max"]) / 2
        mid_rh = (r["rh_min"] + r["rh_max"]) / 2
        now = datetime.now()

        if scenario.startswith("A"):
            values = [
                (mid_temp, mid_rh, now.isoformat(timespec="seconds"))
            ]
            explanation = (
                "A normal reading is added within the configured reference ranges."
            )
        elif scenario.startswith("B"):
            values = [
                (
                    mid_temp,
                    mid_rh,
                    (now - timedelta(minutes=5)).isoformat(timespec="seconds"),
                ),
                (
                    r["temp_max"] + 3,
                    mid_rh,
                    now.isoformat(timespec="seconds"),
                ),
            ]
            explanation = "A brief five-minute temperature excursion is simulated."
        elif scenario.startswith("C"):
            values = [
                (
                    r["temp_max"] + 5,
                    mid_rh,
                    (now - timedelta(hours=8)).isoformat(timespec="seconds"),
                ),
                (
                    r["temp_max"] + 6,
                    mid_rh,
                    (now - timedelta(hours=4)).isoformat(timespec="seconds"),
                ),
                (
                    r["temp_max"] + 7,
                    mid_rh,
                    now.isoformat(timespec="seconds"),
                ),
            ]
            explanation = (
                "Adverse readings are simulated across an eight-hour period "
                "to demonstrate accumulated exposure."
            )
        else:
            values = [
                (None, None, now.isoformat(timespec="seconds"))
            ]
            explanation = (
                "A missing reading is stored and flagged as a data-quality fault."
            )

        st.info(explanation)
        if st.button("Run selected scenario", type="primary"):
            for temp, rh, timestamp in values:
                save_reading(
                    batch_id,
                    temp,
                    rh,
                    scenario,
                    timestamp=timestamp,
                )
            st.success("Scenario readings added to the selected batch.")
            st.rerun()

        st.caption(
            "Scenario timestamps are simulated for repeatable demonstration; "
            "they are not live sensor measurements."
        )

# ---------------------------------------------------------------------
# 14. REFERENCE SETTINGS
# ---------------------------------------------------------------------

elif page == "Reference Settings":
    st.subheader("Configurable produce-specific reference ranges")
    st.warning(
        "These initial values are demonstration placeholders. Check them "
        "against credible produce-specific references before field use."
    )

    produce = st.selectbox(
        "Produce", list(st.session_state.ranges.keys())
    )
    current = st.session_state.ranges[produce]

    with st.form("range_form"):
        col1, col2 = st.columns(2)
        tmin = col1.number_input(
            "Minimum temperature (°C)",
            value=float(current["temp_min"]),
            step=0.5,
        )
        tmax = col2.number_input(
            "Maximum temperature (°C)",
            value=float(current["temp_max"]),
            step=0.5,
        )
        hmin = col1.number_input(
            "Minimum RH (%)",
            value=float(current["rh_min"]),
            step=1.0,
        )
        hmax = col2.number_input(
            "Maximum RH (%)",
            value=float(current["rh_max"]),
            step=1.0,
        )
        save_range = st.form_submit_button("Save reference range")

        if save_range:
            if (
                tmin >= tmax
                or hmin >= hmax
                or hmin < 0
                or hmax > 100
            ):
                st.error(
                    "Invalid range. Minimum must be below maximum; "
                    "RH must be between 0 and 100."
                )
            else:
                st.session_state.ranges[produce] = {
                    "temp_min": tmin,
                    "temp_max": tmax,
                    "rh_min": hmin,
                    "rh_max": hmax,
                }
                write_json(RANGE_FILE, st.session_state.ranges)
                st.success("Range saved permanently.")

    st.dataframe(
        pd.DataFrame([
            {"Produce": name, **values}
            for name, values in st.session_state.ranges.items()
        ]),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Reference settings are stored in reference_ranges.json in the "
        "project directory."
    )

# ---------------------------------------------------------------------
# 15. EXPORT DATA
# ---------------------------------------------------------------------

elif page == "Export Data":
    st.subheader("Export project data")
    readings = load_readings()

    if not readings.empty:
        st.download_button(
            "⬇ Download sensor readings (CSV)",
            readings.to_csv(index=False).encode("utf-8"),
            "freshguard_readings.csv",
            "text/csv",
            use_container_width=True,
        )
    else:
        st.info("No sensor readings to export yet.")

    st.download_button(
        "⬇ Download batches (JSON)",
        json.dumps(batches, indent=2).encode("utf-8"),
        "freshguard_batches.json",
        "application/json",
        use_container_width=True,
    )
    st.download_button(
        "⬇ Download inspections (JSON)",
        json.dumps(inspections, indent=2).encode("utf-8"),
        "freshguard_inspections.json",
        "application/json",
        use_container_width=True,
    )
    st.download_button(
        "⬇ Download reference ranges (JSON)",
        json.dumps(st.session_state.ranges, indent=2).encode("utf-8"),
        "freshguard_reference_ranges.json",
        "application/json",
        use_container_width=True,
    )
    st.caption(f"Project data folder: {APP_DIR}")

# ---------------------------------------------------------------------
# 16. FOOTER
# ---------------------------------------------------------------------

st.divider()
st.markdown(
    "<p class='small-note'>FreshGuard IoT · Minor Project Prototype · "
    "Environmental exposure-risk decision support only. Not a pathogen "
    "detector, freshness measurement instrument or food-safety certification "
    "system.</p>",
    unsafe_allow_html=True,
)
