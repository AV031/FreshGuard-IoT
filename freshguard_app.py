"""
FreshGuard IoT — single-file responsive web application
Run:
    pip install streamlit pandas
    streamlit run freshguard_app.py

Important:
- This prototype implements the report's configurable, explainable RULE-BASED
  environmental exposure-risk model.
- Camera images are for visual inspection records only. No image-based freshness
  or remaining-shelf-life prediction is claimed.
- Default produce ranges below are DEMONSTRATION SETTINGS, not validated food
  safety limits. Review and replace them using credible produce-specific sources.
"""

import json
import csv
import io
import uuid
import random
from pathlib import Path
from datetime import datetime, timedelta

import pandas as pd
import streamlit as st

APP_DIR = Path("freshguard_data")
BATCH_FILE = APP_DIR / "batches.json"
READING_FILE = APP_DIR / "readings.csv"
INSPECTION_FILE = APP_DIR / "inspections.json"
IMAGE_DIR = APP_DIR / "inspection_images"

APP_DIR.mkdir(exist_ok=True)
IMAGE_DIR.mkdir(exist_ok=True)

# Demonstration-only reference ranges. Configure these for your experiment.
# They are not certified storage recommendations or food-safety thresholds.
DEFAULT_RANGES = {
    "Tomato": {"temp_min": 10.0, "temp_max": 22.0, "rh_min": 85.0, "rh_max": 95.0},
    "Potato": {"temp_min": 4.0, "temp_max": 15.0, "rh_min": 85.0, "rh_max": 95.0},
    "Onion": {"temp_min": 0.0, "temp_max": 15.0, "rh_min": 60.0, "rh_max": 75.0},
    "Apple": {"temp_min": 0.0, "temp_max": 4.0, "rh_min": 90.0, "rh_max": 95.0},
    "Banana": {"temp_min": 13.0, "temp_max": 18.0, "rh_min": 85.0, "rh_max": 95.0},
    "Mango": {"temp_min": 10.0, "temp_max": 13.0, "rh_min": 85.0, "rh_max": 95.0},
    "Grapes": {"temp_min": 0.0, "temp_max": 4.0, "rh_min": 90.0, "rh_max": 95.0},
    "Carrot": {"temp_min": 0.0, "temp_max": 4.0, "rh_min": 90.0, "rh_max": 98.0},
    "Cucumber": {"temp_min": 10.0, "temp_max": 13.0, "rh_min": 90.0, "rh_max": 95.0},
    "Spinach": {"temp_min": 0.0, "temp_max": 4.0, "rh_min": 90.0, "rh_max": 98.0},
}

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
.hero { background: linear-gradient(120deg,#103d35,#176b53); padding: 25px 28px;
        border-radius: 18px; color: white; margin-bottom: 20px; }
.hero h1 { color: white; margin: 0; font-size: clamp(1.7rem,4vw,2.5rem); }
.hero p { color: #d9eee5; margin: 7px 0 0 0; }
.metric { background: white; padding: 16px; border-radius: 14px;
          border: 1px solid #e4ebe6; min-height: 105px; }
.metric-label { color:#66756d; font-size: .85rem; }
.metric-value { color:#163d32; font-size:1.8rem; font-weight:800; margin-top:5px; }
.risk-low { background:#e5f6e9; color:#176b35; padding:6px 11px; border-radius:20px; font-weight:700; }
.risk-medium { background:#fff2d7; color:#8b5700; padding:6px 11px; border-radius:20px; font-weight:700; }
.risk-high { background:#fde5e5; color:#a52222; padding:6px 11px; border-radius:20px; font-weight:700; }
.small-note { color:#64736b; font-size:.85rem; }
div[data-testid="stMetric"] { background:white; padding:12px; border-radius:12px; border:1px solid #e4ebe6; }
.stButton>button { border-radius:10px; font-weight:600; }
section[data-testid="stSidebar"] { background:#eaf1ed; }

/* FreshGuard text visibility and contrast fixes */

[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stSidebar"] {
    color: #18352d !important;
}

[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] li,
[data-testid="stWidgetLabel"] p,
[data-testid="stMetricLabel"] p,
[data-testid="stMetricValue"] {
    color: #18352d !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"],
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] p {
    color: #18352d !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    color: #18352d !important;
}

[data-testid="stDataFrame"] {
    background: white !important;
}

[data-testid="stMetric"] {
    background: white !important;
    color: #18352d !important;
    border: 1px solid #dce8df !important;
}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"] {
    color: #18352d !important;
}

input, textarea {
    color: #18352d !important;
}

</style>
""", unsafe_allow_html=True)


def read_json(path, default):
    try:
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        st.warning(f"Could not read {path.name}; starting with an empty dataset.")
    return default


def write_json(path, data):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)


def load_readings():
    if READING_FILE.exists():
        try:
            return pd.read_csv(READING_FILE)
        except Exception:
            return pd.DataFrame(columns=["timestamp", "batch_id", "temperature", "humidity", "source", "valid"])
    return pd.DataFrame(columns=["timestamp", "batch_id", "temperature", "humidity", "source", "valid"])


def save_reading(batch_id, temperature, humidity, source="Manual", timestamp=None):
    timestamp = timestamp or datetime.now().isoformat(timespec="seconds")
    valid = (
        temperature is not None and humidity is not None
        and  -20 <= float(temperature) <= 80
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


def assess_risk(batch, ranges):
    """Explainable exposure scoring; no trained ML model is used."""
    df = get_batch_readings(batch["batch_id"])
    if df.empty:
        return {
            "level": "Low", "score": 0, "reasons": ["No sensor readings recorded yet."],
            "action": "Start monitoring this batch.", "exposure_hours": 0,
            "valid_count": 0, "fault_count": 0,
        }

    valid_df = df[df["valid"] & df["temperature"].notna() & df["humidity"].notna()].copy()
    fault_count = len(df) - len(valid_df)
    reasons = []
    exposure_hours = 0.0
    excursion_count = 0
    r = ranges[batch["produce"]]

    # Exposure duration is estimated between consecutive valid readings.
    # A gap is capped at 24 hours so a missing day does not imply continuous exposure.
    valid_df = valid_df.sort_values("timestamp")
    records = valid_df.to_dict("records")
    for i, rec in enumerate(records):
        temp = float(rec["temperature"])
        rh = float(rec["humidity"])
        temp_bad = not (r["temp_min"] <= temp <= r["temp_max"])
        rh_bad = not (r["rh_min"] <= rh <= r["rh_max"])
        if temp_bad or rh_bad:
            excursion_count += 1
            if temp_bad:
                reasons.append(f"Temperature {temp:.1f}°C outside configured range "
                                f"{r['temp_min']:.1f}–{r['temp_max']:.1f}°C.")
            if rh_bad:
                reasons.append(f"Relative humidity {rh:.1f}% outside configured range "
                                f"{r['rh_min']:.1f}–{r['rh_max']:.1f}%.")
            if i > 0:
                previous = pd.to_datetime(records[i - 1]["timestamp"])
                current = pd.to_datetime(rec["timestamp"])
                gap = max(0.0, min((current - previous).total_seconds() / 3600, 24.0))
                exposure_hours += gap

    # Simple transparent demonstration score: duration + repeated excursions.
    score = min(100, int(exposure_hours * 8 + max(0, excursion_count - 1) * 8))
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
        action = "Check the sensor/data source before relying on this batch assessment."

    return {
        "level": level, "score": score, "reasons": list(dict.fromkeys(reasons)),
        "action": action, "exposure_hours": round(exposure_hours, 2),
        "valid_count": len(valid_df), "fault_count": fault_count,
    }


def risk_badge(level):
    css = {"Low": "risk-low", "Medium": "risk-medium", "High": "risk-high"}.get(level, "risk-medium")
    return f'<span class="{css}">{level} Risk</span>'


batches = read_json(BATCH_FILE, [])
inspections = read_json(INSPECTION_FILE, [])
if "ranges" not in st.session_state:
    st.session_state.ranges = DEFAULT_RANGES.copy()

# Sidebar navigation
st.sidebar.markdown("## 🥬 FreshGuard IoT")
st.sidebar.caption("Spoilage-risk early-warning system")
page = st.sidebar.radio(
    "NAVIGATION",
    ["Dashboard", "Register Batch", "Camera Inspection", "Sensor Monitoring",
     "Alerts & History", "Test Scenarios", "Reference Settings", "Export Data"],
)
st.sidebar.divider()
st.sidebar.caption("Simulation-first prototype • CSV / JSON local storage")
st.sidebar.info("Risk estimates environmental exposure. It does not certify freshness or food safety.")

st.markdown("""
<div class="hero">
  <h1>🥬 FreshGuard IoT</h1>
  <p>Smart environmental monitoring and explainable spoilage-risk alerts for fresh-produce vendors.</p>
</div>
""", unsafe_allow_html=True)

if page == "Dashboard":
    results = [(b, assess_risk(b, st.session_state.ranges)) for b in batches]
    low = sum(x["level"] == "Low" for _, x in results)
    medium = sum(x["level"] == "Medium" for _, x in results)
    high = sum(x["level"] == "High" for _, x in results)
    total_readings = len(load_readings())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Registered batches", len(batches))
    c2.metric("Low risk", low)
    c3.metric("Medium risk", medium)
    c4.metric("High risk", high)

    st.subheader("Batch monitoring overview")
    if not results:
        st.info("No batches registered. Open **Register Batch** to add your first produce batch.")
    else:
        for b, result in results:
            with st.container(border=True):
                left, middle, right = st.columns([2, 1, 2])
                left.markdown(f"**{b['produce']}** · Batch `{b['batch_id']}`")
                left.caption(f"Quantity: {b['quantity']} {b['unit']} · Added: {b['entry_time']}")
                middle.markdown(risk_badge(result["level"]), unsafe_allow_html=True)
                middle.caption(f"Exposure score: {result['score']}/100")
                right.write(result["action"])
                with st.expander("Why this risk level?"):
                    for reason in result["reasons"]:
                        st.write("• " + reason)
    st.subheader("Risk distribution")
    if batches:
        chart_df = pd.DataFrame({"Risk level": ["Low", "Medium", "High"],
                                 "Batches": [low, medium, high]}).set_index("Risk level")
        st.bar_chart(chart_df)
    st.caption(f"Total sensor records stored: {total_readings}")

elif page == "Register Batch":
    st.subheader("Register a produce batch")
    with st.form("register_batch", clear_on_submit=True):
        col1, col2 = st.columns(2)
        produce = col1.selectbox("Produce type", list(st.session_state.ranges.keys()))
        quantity = col2.number_input("Quantity", min_value=0.1, value=10.0, step=0.5)
        unit = col2.selectbox("Unit", ["kg", "crates", "boxes", "pieces"])
        notes = st.text_area("Batch notes (optional)", placeholder="Supplier, storage location, visual notes...")
        submitted = st.form_submit_button("＋ Register batch", use_container_width=True)
        if submitted:
            batch_id = "FG-" + uuid.uuid4().hex[:8].upper()
            batches.append({
                "batch_id": batch_id, "produce": produce, "quantity": quantity,
                "unit": unit, "entry_time": datetime.now().isoformat(timespec="seconds"),
                "notes": notes,
            })
            write_json(BATCH_FILE, batches)
            st.success(f"Batch registered successfully: {batch_id}")
            st.rerun()
    st.divider()
    st.subheader("Existing batches")
    if batches:
        st.dataframe(pd.DataFrame(batches), use_container_width=True, hide_index=True)
    else:
        st.caption("No batches yet.")

elif page == "Camera Inspection":
    st.subheader("Camera-based visual inspection record")
    st.warning("The camera records an image for human inspection. This prototype does not use a trained image model and cannot infer freshness or remaining shelf life from pixels.")
    if not batches:
        st.info("Register a batch before adding an inspection.")
    else:
        selected_id = st.selectbox(
            "Select batch",
            [b["batch_id"] for b in batches],
            format_func=lambda x: f"{x} — {next(b['produce'] for b in batches if b['batch_id'] == x)}",
        )
        st.markdown("#### Capture using device camera")
        camera_image = st.camera_input("Take a photograph of the produce")
        st.markdown("#### Or upload an image")
        uploaded_image = st.file_uploader("Upload produce photograph", type=["jpg", "jpeg", "png", "webp"])
        image_file = camera_image or uploaded_image
        if image_file:
            st.image(image_file, caption="Inspection image", use_container_width=True)
            col1, col2 = st.columns(2)
            visual_status = col1.selectbox("Observed visual condition", ["Looks normal", "Minor visible damage", "Soft / wrinkled", "Visible mould / decay", "Uncertain"])
            inspector_notes = col2.text_input("Inspection notes", placeholder="Describe visible observations")
            if st.button("Save inspection record", type="primary"):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                image_path = IMAGE_DIR / f"{selected_id}_{stamp}_{uuid.uuid4().hex[:4]}.jpg"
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
            st.write(f"**{item['batch_id']}** · {item['timestamp']} · {item['observed_condition']}")
            if item.get("notes"):
                st.caption(item["notes"])
            p = Path(item.get("image_path", ""))
            if p.exists():
                with st.expander("View saved image"):
                    st.image(str(p), use_container_width=True)
    else:
        st.caption("No visual inspections recorded.")

elif page == "Sensor Monitoring":
    st.subheader("Temperature and relative-humidity monitoring")
    if not batches:
        st.info("Register a batch first.")
    else:
        batch_id = st.selectbox(
            "Choose batch", [b["batch_id"] for b in batches],
            format_func=lambda x: f"{x} — {next(b['produce'] for b in batches if b['batch_id'] == x)}",
        )
        col1, col2 = st.columns(2)
        temperature = col1.number_input("Temperature (°C)", min_value=-50.0, max_value=100.0, value=20.0, step=0.5)
        humidity = col2.number_input("Relative humidity (%)", min_value=-10.0, max_value=150.0, value=70.0, step=1.0)
        if st.button("Save sensor reading", type="primary", use_container_width=True):
            ok = save_reading(batch_id, temperature, humidity, "Manual")
            if ok:
                st.success("Reading recorded.")
            else:
                st.error("Implausible sensor value flagged as a data-quality fault.")
            st.rerun()

        st.markdown("#### Generate simulated sensor reading")
        sim_col1, sim_col2 = st.columns(2)
        sim_temp = sim_col1.slider("Simulated temperature (°C)", -5.0, 45.0, 22.0, 0.5)
        sim_rh = sim_col2.slider("Simulated relative humidity (%)", 10.0, 100.0, 70.0, 1.0)
        if st.button("＋ Add simulated reading"):
            save_reading(batch_id, sim_temp, sim_rh, "Python simulation")
            st.success("Simulated reading added.")
            st.rerun()

        df = get_batch_readings(batch_id)
        st.divider()
        st.subheader("Reading history")
        if not df.empty:
            st.dataframe(df.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
            chart = df[df["valid"]].set_index("timestamp")[["temperature", "humidity"]]
            if not chart.empty:
                st.line_chart(chart)
            batch = next(b for b in batches if b["batch_id"] == batch_id)
            result = assess_risk(batch, st.session_state.ranges)
            st.markdown(f"### Current assessment: {risk_badge(result['level'])}", unsafe_allow_html=True)
            st.write(f"**Exposure score:** {result['score']}/100")
            st.write(f"**Estimated adverse exposure duration:** {result['exposure_hours']} hours")
            st.write(f"**Recommended action:** {result['action']}")
            for reason in result["reasons"]:
                st.write("• " + reason)
        else:
            st.info("No readings for this batch yet.")

elif page == "Alerts & History":
    st.subheader("Explainable alerts")
    if not batches:
        st.info("No batches registered.")
    else:
        for batch in batches:
            result = assess_risk(batch, st.session_state.ranges)
            with st.container(border=True):
                st.markdown(f"**{batch['produce']} — {batch['batch_id']}**")
                st.markdown(risk_badge(result["level"]), unsafe_allow_html=True)
                st.write("**Contributing factors**")
                for reason in result["reasons"]:
                    st.write("• " + reason)
                st.info("Recommended next step: " + result["action"])
    st.divider()
    st.subheader("Raw sensor history")
    readings = load_readings()
    if not readings.empty:
        st.dataframe(readings.sort_values("timestamp", ascending=False), use_container_width=True, hide_index=True)
    else:
        st.caption("No sensor records available.")

elif page == "Test Scenarios":
    st.subheader("Planned experimental scenarios")
    st.write("Select a scenario to add controlled readings to a batch and demonstrate the report's test plan.")
    if not batches:
        st.info("Register a batch first.")
    else:
        batch_id = st.selectbox("Test batch", [b["batch_id"] for b in batches])
        scenario = st.selectbox("Scenario", [
            "A. Normal conditions", "B. Short excursion",
            "C. Prolonged excursion", "D. Sensor fault",
        ])
        batch = next(b for b in batches if b["batch_id"] == batch_id)
        r = st.session_state.ranges[batch["produce"]]
        mid_temp = (r["temp_min"] + r["temp_max"]) / 2
        mid_rh = (r["rh_min"] + r["rh_max"]) / 2
        now = datetime.now()
        if scenario.startswith("A"):
            values = [(mid_temp, mid_rh, now.isoformat(timespec="seconds"))]
            explanation = "A normal reading is added within the configured reference ranges."
        elif scenario.startswith("B"):
            values = [(mid_temp, mid_rh, (now - timedelta(minutes=5)).isoformat(timespec="seconds")),
                      (r["temp_max"] + 3, mid_rh, now.isoformat(timespec="seconds"))]
            explanation = "A brief five-minute temperature excursion is simulated."
        elif scenario.startswith("C"):
            values = [(r["temp_max"] + 5, mid_rh, (now - timedelta(hours=8)).isoformat(timespec="seconds")),
                      (r["temp_max"] + 6, mid_rh, (now - timedelta(hours=4)).isoformat(timespec="seconds")),
                      (r["temp_max"] + 7, mid_rh, now.isoformat(timespec="seconds"))]
            explanation = "Adverse readings are simulated across an eight-hour period to demonstrate accumulated exposure."
        else:
            values = [(None, None, now.isoformat(timespec="seconds"))]
            explanation = "A missing reading is stored and flagged as a data-quality fault."
        st.info(explanation)
        if st.button("Run selected scenario", type="primary"):
            for temp, rh, timestamp in values:
                save_reading(batch_id, temp, rh, scenario, timestamp=timestamp)
            st.success("Scenario readings added to the selected batch.")
            st.rerun()
        st.caption("Scenario timestamps are simulated for repeatable demonstration; they are not live sensor measurements.")

elif page == "Reference Settings":
    st.subheader("Configurable produce-specific reference ranges")
    st.warning("These initial values are demonstration placeholders. They must be checked against credible produce-specific references before any field use.")
    produce = st.selectbox("Produce", list(st.session_state.ranges.keys()))
    current = st.session_state.ranges[produce]
    with st.form("range_form"):
        c1, c2 = st.columns(2)
        tmin = c1.number_input("Minimum temperature (°C)", value=float(current["temp_min"]), step=0.5)
        tmax = c2.number_input("Maximum temperature (°C)", value=float(current["temp_max"]), step=0.5)
        hmin = c1.number_input("Minimum RH (%)", value=float(current["rh_min"]), step=1.0)
        hmax = c2.number_input("Maximum RH (%)", value=float(current["rh_max"]), step=1.0)
        save_range = st.form_submit_button("Save reference range")
        if save_range:
            if tmin >= tmax or hmin >= hmax or hmin < 0 or hmax > 100:
                st.error("Invalid range. Minimum must be below maximum; RH must be between 0 and 100.")
            else:
                st.session_state.ranges[produce] = {
                    "temp_min": tmin, "temp_max": tmax, "rh_min": hmin, "rh_max": hmax
                }
                st.success("Range updated for this application session.")
    st.dataframe(pd.DataFrame([
        {"Produce": name, **values} for name, values in st.session_state.ranges.items()
    ]), use_container_width=True, hide_index=True)
    st.caption("Current settings are session-level. Export or copy them before closing the app.")

elif page == "Export Data":
    st.subheader("Export project data")
    readings = load_readings()
    if not readings.empty:
        st.download_button("⬇ Download sensor readings (CSV)",
                           readings.to_csv(index=False).encode("utf-8"),
                           "freshguard_readings.csv", "text/csv", use_container_width=True)
    else:
        st.info("No sensor readings to export yet.")
    st.download_button("⬇ Download batches (JSON)",
                       json.dumps(batches, indent=2).encode("utf-8"),
                       "freshguard_batches.json", "application/json", use_container_width=True)
    st.download_button("⬇ Download inspections (JSON)",
                       json.dumps(inspections, indent=2).encode("utf-8"),
                       "freshguard_inspections.json", "application/json", use_container_width=True)
    st.download_button("⬇ Download reference ranges (JSON)",
                       json.dumps(st.session_state.ranges, indent=2).encode("utf-8"),
                       "freshguard_reference_ranges.json", "application/json", use_container_width=True)
    st.caption(f"Local application data folder: {APP_DIR.resolve()}")

st.divider()
st.markdown(
    "<p class='small-note'>FreshGuard IoT · Minor Project Prototype · "
    "Environmental exposure-risk decision support only. "
    "Not a pathogen detector, freshness measurement instrument or food-safety certification system.</p>",
    unsafe_allow_html=True,
)
