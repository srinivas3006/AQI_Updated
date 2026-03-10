from flask import Flask, request, render_template
from flask_cors import cross_origin
import pandas as pd
import pickle
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")

CLASS_MODEL_PATH = os.path.join(MODEL_DIR, "finalized_model.pkl")
REG_MODEL_PATH = os.path.join(MODEL_DIR, "finalized_model_regressor.pkl")

# -------------------------------
# AUTO TRAIN MODEL IF NOT EXISTS
# -------------------------------
def train_and_save_models():
    print("⚙️ Training models...")

    df = pd.read_csv("dataset.csv")
    df['Date'] = pd.to_datetime(df['Date'])

    cols = ['PM2.5','PM10','NO','NO2','NOx','NH3','CO','SO2','O3','Benzene','Toluene','Xylene','AQI']
    for col in cols:
        df[col] = df[col].fillna(df[col].median())

    df['AQI_Bucket'] = df['AQI_Bucket'].fillna('Moderate')
    df = df.drop_duplicates()

    aqi_map = {
        'Severe': 0,
        'Very Poor': 1,
        'Poor': 2,
        'Moderate': 3,
        'Satisfactory': 4,
        'Good': 5
    }
    df['AQI_Class'] = df['AQI_Bucket'].map(aqi_map)

    X = df[['PM2.5','PM10','NO','NO2','NOx','NH3','CO','SO2','O3','Benzene','Toluene','Xylene']]
    y_class = df['AQI_Class']
    y_reg = df['AQI']

    X_train, _, y_train_c, _ = train_test_split(X, y_class, test_size=0.2, random_state=42)
    _, _, y_train_r, _ = train_test_split(X, y_reg, test_size=0.2, random_state=42)

    clf = RandomForestClassifier(n_estimators=200, random_state=42)
    reg = RandomForestRegressor(n_estimators=200, random_state=42)

    clf.fit(X_train, y_train_c)
    reg.fit(X_train, y_train_r)

    os.makedirs(MODEL_DIR, exist_ok=True)

    pickle.dump(clf, open(CLASS_MODEL_PATH, "wb"))
    pickle.dump(reg, open(REG_MODEL_PATH, "wb"))

    print("✅ Models trained and saved")

# --------------------------------
# LOAD OR TRAIN MODELS
# --------------------------------
if not os.path.exists(CLASS_MODEL_PATH) or not os.path.exists(REG_MODEL_PATH):
    train_and_save_models()

model = pickle.load(open(CLASS_MODEL_PATH, "rb"))
model1 = pickle.load(open(REG_MODEL_PATH, "rb"))

aqi_reverse = {
    0: 'Severe',
    1: 'Very Poor',
    2: 'Poor',
    3: 'Moderate',
    4: 'Satisfactory',
    5: 'Good'
}

# --------------------------------
# FLASK ROUTES
# --------------------------------
@app.route("/")
@cross_origin()
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
@cross_origin()
def predict():
    try:
        features = [
            float(request.form["PM2"]),
            float(request.form["PM10"]),
            float(request.form["NO"]),
            float(request.form["NO2"]),
            float(request.form["NOx"]),
            float(request.form["NH3"]),
            float(request.form["CO"]),
            float(request.form["SO2"]),
            float(request.form["O3"]),
            float(request.form["Benzene"]),
            float(request.form["Toluene"]),
            float(request.form["Xylene"])
        ]

        class_pred = model.predict([features])[0]
        aqi_pred = model1.predict([features])[0]

        return render_template(
            "index.html",
            prediction_text=f"Predicted Air Quality Class Is : {aqi_reverse[class_pred]}",
            prediction_text1=f"Predicted Air Quality Index Is : {round(aqi_pred,2)}"
        )

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {e}")

if __name__ == "__main__":
    app.run(debug=True)
