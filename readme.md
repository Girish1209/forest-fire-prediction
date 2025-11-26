🔥 Forest Fire Risk Prediction using Linear Regression (Built from Scratch)

This project predicts the burned forest area (in hectares) and classifies the fire risk level for a given set of environmental conditions using a Linear Regression model built from scratch using NumPy & matrix algebra (Normal Equation) — no sklearn, no ML libraries.

It also includes a Streamlit-based dashboard for interactive visualization and fire-risk analysis.

🚀 Key Features
Feature	Description
🔥 Linear Regression from scratch	Implemented using NumPy (Normal Equation of linear algebra)
🌲 Forest fire dataset	Trained on forestfires.csv
📊 Real-world analytics UI	Streamlit dashboard for risk monitoring & predictions
🧪 No ML library used	Pure manual math → NumPy only
📈 Model evaluates risk level	Low / Medium / High (based on burned area)
📂 Batch CSV prediction	Upload CSV → Get predictions & risk scores for multiple days
📥 Exportable outputs	Download prediction results as CSV
📉 Metrics + Graphs	RMSE, R², Precision, Recall, F1-score visualized using Matplotlib
🧠 Model Training

The model was trained using:

✔ Techniques Used

One-hot encoding of month & day

Log transform of target (to reduce skewness)

Feature standardization

Linear Regression via Normal Equation (closed-form)

Back-transform using exp(x) - 1

Fire-risk classification threshold → 5 hectares

🔍 Evaluation Metrics

| Metric | Train | Test |
|---|---|
| RMSE | computed |
| R² Score | computed |
| Precision / Recall / F1 | reported & visualized |

(values will display inside Streamlit UI)

📊 Streamlit Dashboard Overview
📌 Tabs Included
Tab	What it Does
Dashboard	Model metrics + R² chart + classification graph
Single-Day Prediction	Enter environmental values → predict area + risk level
Batch Predictions	Upload CSV → process multiple records → download results
🔥 Run Locally
pip install numpy pandas matplotlib streamlit
python train_forest_fire_model.py
streamlit run app.py


Opens automatically at:

http://localhost:8501

📁 Project Structure
📦 Forest-Fire-Prediction
│── forestfires.csv
│── train_forest_fire_model.py   # Training using NumPy manual regression
│── app.py                       # Streamlit UI for predictions + analytics
│── forest_fire_model.npz        # Saved model weights & metrics
│── README.md

🌍 Real-World Use Case & Impact

🔥 Can assist forest departments in early fire prediction
📈 Helps authorities allocate patrol units efficiently
🏞 Preventive planning → reduced environmental damage
💸 Potential to save millions in fire-control & damage recovery cost

🚨 Instead of reacting to fires — this model can predict them before ignition risk becomes high.