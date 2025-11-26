import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

# ----------------- Load model ----------------- #

model = np.load("forest_fire_model.npz", allow_pickle=True)

w = model["w"]
mean = model["mean"]
std = model["std"]
feature_columns = model["feature_columns"]
threshold = float(model["threshold"])

train_rmse = float(model["train_rmse"])
test_rmse = float(model["test_rmse"])
train_r2 = float(model["train_r2"])
test_r2 = float(model["test_r2"])
precision = float(model["precision"])
recall = float(model["recall"])
f1 = float(model["f1"])


# ----------------- Helper functions ----------------- #

def preprocess_single_sample(x, feature_columns, month, day):
    """
    x: dict of numeric features (X, Y, FFMC, DMC, DC, ISI, temp, RH, wind, rain)
    month, day: strings like 'mar', 'fri'
    Returns: 1D numpy array of features matching training feature_columns
    """
    df = pd.DataFrame([x])
    df["month"] = month
    df["day"] = day

    df_enc = pd.get_dummies(df, columns=["month", "day"], drop_first=True)
    df_enc = df_enc.reindex(columns=feature_columns, fill_value=0)
    return df_enc.values[0]


def preprocess_batch(df_input: pd.DataFrame, feature_columns):
    """
    Preprocess a batch dataframe with the same columns as forestfires.csv
    (at least: X,Y,FFMC,DMC,DC,ISI,temp,RH,wind,rain,month,day)
    Returns: feature matrix aligned with training columns.
    """
    df = df_input.copy()
    # defensive: lower-case month/day if strings
    if "month" in df.columns:
        df["month"] = df["month"].astype(str).str.lower()
    if "day" in df.columns:
        df["day"] = df["day"].astype(str).str.lower()

    df_enc = pd.get_dummies(df, columns=["month", "day"], drop_first=True)
    df_enc = df_enc.reindex(columns=feature_columns, fill_value=0)
    return df_enc.values


def standardize_single(x_vec, mean, std):
    return (x_vec - mean) / std


def add_bias_single(x_vec_std):
    return np.r_[1.0, x_vec_std]  # prepend bias term


def predict_area(x_vec_std, w):
    x_bias = add_bias_single(x_vec_std)
    y_log_pred = x_bias @ w
    y_pred = np.expm1(y_log_pred)
    return float(y_pred)


def risk_level(area, threshold):
    """
    Simple interpretation layer for business / disaster-management teams.
    """
    if area >= threshold * 2:
        return "🔴 HIGH", "Activate emergency protocols, fire crews, and alerts."
    elif area >= threshold:
        return "🟠 MEDIUM", "Increase patrols and readiness; monitor conditions closely."
    else:
        return "🟢 LOW", "Normal monitoring is sufficient."


# ----------------- Streamlit Layout ----------------- #

st.set_page_config(
    page_title="Forest Fire Risk Analytics",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Sidebar
st.sidebar.title("🌲 Forest Fire Prediction")
st.sidebar.markdown(
    """
A **from-scratch Linear Regression model (NumPy + matrix algebra)** 
trained on the classic `forestfires` dataset.

**Use cases:**
- Fire department decision support  
- Daily risk dashboard for forest officers  
- Policy simulations & "what-if" analysis  
"""
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Model threshold for high-risk:**")
st.sidebar.write(f"Area ≥ `{threshold} ha` ⇒ High risk")

st.sidebar.markdown("---")
st.sidebar.info(
    "Tip: Use the *Batch Predictions* tab to upload a CSV and generate risk "
    "for many days at once."
)

st.title("🔥 Forest Fire Risk Analytics Dashboard")


# ----------------- Tabs ----------------- #

tab_dashboard, tab_single, tab_batch = st.tabs(
    ["📊 Model Dashboard", "🧮 Single-Day Prediction", "📂 Batch Predictions"]
)


# ======================= TAB 1: DASHBOARD ======================= #

with tab_dashboard:
    st.subheader("Overall Model Performance")

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Train RMSE (ha)", f"{train_rmse:.3f}")
        st.metric("Test RMSE (ha)", f"{test_rmse:.3f}")
    with col2:
        st.metric("Train R²", f"{train_r2:.3f}")
        st.metric("Test R²", f"{test_r2:.3f}")

    st.markdown("### Regression Quality (R² Scores)")
    fig1, ax1 = plt.subplots()
    ax1.bar(["Train R²", "Test R²"], [train_r2, test_r2])
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("R²")
    ax1.set_title("R² Comparison")
    ax1.grid(axis="y", linestyle="--", alpha=0.5)
    st.pyplot(fig1)

    st.markdown("---")
    st.markdown("### High-Risk Classification Metrics (area ≥ 5 ha)")

    col3, col4, col5 = st.columns(3)
    with col3:
        st.metric("Precision", f"{precision:.3f}")
    with col4:
        st.metric("Recall", f"{recall:.3f}")
    with col5:
        st.metric("F1-score", f"{f1:.3f}")

    fig2, ax2 = plt.subplots()
    ax2.bar(["Precision", "Recall", "F1-score"], [precision, recall, f1])
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Score")
    ax2.set_title("Classification Metrics")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    st.pyplot(fig2)

    st.markdown("---")
    st.markdown(
        """
**How to interpret:**  
- **High Precision** → When the model says *“High Risk”*, it’s usually correct.  
- **High Recall** → It catches most of the truly dangerous days.  
- **High F1** → Balanced tradeoff between missing fires and raising false alarms.
"""
    )


# =================== TAB 2: SINGLE DAY PREDICTION =================== #

with tab_single:
    st.subheader("Predict Risk for a Single Day")

    st.markdown("Enter expected conditions for a particular day:")

    col_xy = st.columns(2)
    with col_xy[0]:
        X_coord = st.number_input("X (1–9)", min_value=1, max_value=9, value=4)
    with col_xy[1]:
        Y_coord = st.number_input("Y (1–9)", min_value=1, max_value=9, value=4)

    months = ["jan", "feb", "mar", "apr", "may", "jun",
              "jul", "aug", "sep", "oct", "nov", "dec"]
    days = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]

    col_md = st.columns(2)
    with col_md[0]:
        month = st.selectbox("Month", months, index=7)  # default aug
    with col_md[1]:
        day = st.selectbox("Day of week", days, index=4)  # default fri

    FFMC = st.slider("FFMC (Fine Fuel Moisture Code)", 0.0, 100.0, 85.0)
    DMC = st.slider("DMC (Duff Moisture Code)", 0.0, 300.0, 50.0)
    DC = st.slider("DC (Drought Code)", 0.0, 900.0, 200.0)
    ISI = st.slider("ISI (Initial Spread Index)", 0.0, 60.0, 10.0)
    temp = st.slider("Temperature (°C)", -5.0, 40.0, 20.0)
    RH = st.slider("Relative Humidity (%)", 0.0, 100.0, 40.0)
    wind = st.slider("Wind (km/h)", 0.0, 40.0, 4.0)
    rain = st.slider("Rain (mm)", 0.0, 10.0, 0.0)

    if st.button("Predict Burned Area & Risk (Single Day)"):
        x_numeric = {
            "X": X_coord,
            "Y": Y_coord,
            "FFMC": FFMC,
            "DMC": DMC,
            "DC": DC,
            "ISI": ISI,
            "temp": temp,
            "RH": RH,
            "wind": wind,
            "rain": rain,
        }

        x_vec = preprocess_single_sample(x_numeric, feature_columns, month, day)
        x_vec_std = standardize_single(x_vec, mean, std)
        area_pred = predict_area(x_vec_std, w)

        risk_tag, recommendation = risk_level(area_pred, threshold)

        st.markdown("### 🔍 Prediction Result")
        st.write(f"**Predicted burned area:** `{area_pred:.2f} ha`")

        if "HIGH" in risk_tag:
            st.error(f"{risk_tag} — {recommendation}")
        elif "MEDIUM" in risk_tag:
            st.warning(f"{risk_tag} — {recommendation}")
        else:
            st.success(f"{risk_tag} — {recommendation}")

        # Simple gauge-like bar using matplotlib
        st.markdown("#### Risk Visualization")
        fig3, ax3 = plt.subplots()
        ax3.barh(["Fire Risk"], [area_pred])
        ax3.axvline(threshold, linestyle="--", label="High-risk threshold")
        ax3.set_xlabel("Predicted burned area (ha)")
        ax3.legend()
        st.pyplot(fig3)


# =================== TAB 3: BATCH PREDICTIONS =================== #

with tab_batch:
    st.subheader("Batch Predictions from CSV")
    st.markdown(
        """
Upload a CSV file with at least these columns:

`X, Y, month, day, FFMC, DMC, DC, ISI, temp, RH, wind, rain`  
(You can also include `area` if you want, but it's not required for prediction.)
"""
    )

    uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            df_input = pd.read_csv(uploaded_file)
            st.write("📄 Preview of uploaded data:")
            st.dataframe(df_input.head())

            # Ensure necessary columns exist
            required_cols = ["X", "Y", "month", "day", "FFMC", "DMC", "DC", "ISI", "temp", "RH", "wind", "rain"]
            missing = [c for c in required_cols if c not in df_input.columns]
            if missing:
                st.error(f"Missing required columns: {missing}")
            else:
                # preprocess & predict
                X_batch = preprocess_batch(df_input[required_cols], feature_columns)
                X_batch_std = (X_batch - mean) / std

                preds = []
                risks = []
                levels = []
                for row in X_batch_std:
                    area_pred = predict_area(row, w)
                    preds.append(area_pred)
                    tag, _ = risk_level(area_pred, threshold)
                    risks.append("HIGH" if "HIGH" in tag else ("MEDIUM" if "MEDIUM" in tag else "LOW"))
                    levels.append(tag)

                df_output = df_input.copy()
                df_output["predicted_area_ha"] = preds
                df_output["risk_level"] = risks
                df_output["risk_tag"] = levels

                st.markdown("### ✅ Batch Prediction Results")
                st.dataframe(df_output.head())

                # Aggregate stats
                st.markdown("### Aggregate Risk Summary")
                counts = df_output["risk_level"].value_counts().reindex(["LOW", "MEDIUM", "HIGH"], fill_value=0)
                fig4, ax4 = plt.subplots()
                ax4.bar(counts.index, counts.values)
                ax4.set_ylabel("Number of days")
                ax4.set_title("Risk Category Distribution")
                st.pyplot(fig4)

                # Download button
                csv_out = df_output.to_csv(index=False).encode("utf-8")
                st.download_button(
                    label="⬇️ Download predictions as CSV",
                    data=csv_out,
                    file_name="forest_fire_batch_predictions.csv",
                    mime="text/csv",
                )

        except Exception as e:
            st.error(f"Failed to process file: {e}")
