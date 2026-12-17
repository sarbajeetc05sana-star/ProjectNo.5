# ProjectNo.5
CREDIT CARD FRAUD DETECT
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline

# ---------------------------------------------------------
# 1. Train the Leakage-Free Fraud Detection Model
# ---------------------------------------------------------
print("Training banking fraud detection model... Please wait.")

X_raw, y = make_classification(
    n_samples=10000,
    n_features=30,
    n_informative=12,
    n_redundant=6,
    weights=[0.995, 0.005],
    flip_y=0.001,
    random_state=42,
)

cols = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
X = pd.DataFrame(X_raw, columns=cols)
X["Time"] = np.linspace(0, 172800, len(X))
X["Amount"] = np.abs(X["Amount"]) * 50

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

preprocessor = ColumnTransformer(
    transformers=[("robust_scale", RobustScaler(), ["Time", "Amount"])],
    remainder="passthrough",
)

fraud_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("smote", SMOTE(sampling_strategy=0.5, k_neighbors=5, random_state=42)),
        ("classifier", RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
    ]
)

fraud_pipeline.fit(X_train, y_train)
print("Model ready for live transaction scoring!\n")


# ---------------------------------------------------------
# 2. Live Transaction Risk Analyzer Function
# ---------------------------------------------------------
def evaluate_live_transaction(amount, time_sec, v_signals):
    """
    Scores a single user transaction and flags negative behavioral signals.
    """
    # Build single-row DataFrame matching training columns
    tx_data = {"Time": [time_sec], "Amount": [amount]}
    for i in range(1, 29):
        tx_data[f"V{i}"] = [v_signals.get(f"V{i}", 0.0)]

    tx_df = pd.DataFrame(tx_data)[cols]

    # Get model fraud probability (0.0 to 1.0)
    model_prob = fraud_pipeline.predict_proba(tx_df)[0][1]

    # Detect negative anonymized behavioral/device signals (e.g., < -2.0)
    negative_flags = []
    signal_descriptions = {
        "V1": "Unusual merchant category deviation",
        "V4": "Abnormal transaction velocity / rapid repeat swipes",
        "V10": "Unrecognized device fingerprint or IP mismatch",
        "V12": "Irregular geographic location jump",
        "V14": "High-risk behavioral/spending anomaly",
        "V17": "Suspicious card-not-present / terminal pattern",
    }

    severe_negative_count = 0
    for sig_name, val in v_signals.items():
        if val <= -2.0:
            severe_negative_count += 1
            desc = signal_descriptions.get(sig_name, "Anonymized behavioral/device anomaly")
            negative_flags.append(f"  [!] Negative Signal {sig_name} ({val}): {desc}")

    # Combine ML probability with severe negative signal & high-amount boosts
    # (Simulates a real bank's hybrid ML + Rules engine)
    adjusted_risk = model_prob + (severe_negative_count * 0.14)
    if amount > 50000:  # High-value transaction threshold (e.g., INR 50,000)
        adjusted_risk += 0.15
    adjusted_risk = min(adjusted_risk, 0.99)

    # Determine Risk Tier & Banking Action
    if adjusted_risk < 0.25:
        risk_tier = "LOW RISK"
        action = "APPROVED - Transaction processed smoothly."
    elif adjusted_risk <= 0.65:
        risk_tier = "MEDIUM RISK"
        action = "STEP-UP AUTHENTICATION - Send OTP / SMS confirmation to cardholder."
    else:
        risk_tier = "HIGH RISK"
        action = "BLOCKED - Transaction declined & card temporarily frozen."

    # Print Detailed Banking Output
    print("=" * 60)
    print(f"TRANSACTION SUMMARY | Amount: {amount:,.2f} | Time: {time_sec}s")
    print("-" * 60)
    print(f"Calculated Fraud Risk Score : {adjusted_risk * 100:.1f}%")
    print(f"Risk Classification         : {risk_tier}")
    print(f"Banking System Action       : {action}")

    if negative_flags:
        print("\nBehavioral & Device Signal Warnings:")
        for flag in negative_flags:
            print(flag)
    else:
        print("\nBehavioral & Device Signal Warnings: None (All signals normal)")
    print("=" * 60 + "\n")


# ---------------------------------------------------------
# 3. Interactive User Input Loop
# ---------------------------------------------------------
while True:
    print("Enter Credit Card Transaction Details (or type 'exit' to quit):")
    user_amount = input("1. Transaction Amount (e.g., 1500 or 85000): ").strip()
    if user_amount.lower() == "exit":
        break

    try:
        amount_val = float(user_amount)
        time_val = float(input("2. Time since first transaction in seconds (e.g., 45000): ").strip())

        print("3. Enter key anonymized behavioral/device signals (negative values like -3.5 indicate anomalies, 0 is normal):")
        v4 = float(input("   - V4  (Velocity / Swipe frequency, e.g., 0.1 or -3.2): ").strip())
        v10 = float(input("   - V10 (Device / IP match score, e.g., 0.5 or -4.0): ").strip())
        v14 = float(input("   - V14 (Spending behavior score, e.g., 0.2 or -5.1): ").strip())
        v17 = float(input("   - V17 (Terminal / Location pattern, e.g., 0.0 or -3.8): ").strip())

        # Populate V1-V28 (default 0.0 for unentered features)
        user_signals = {f"V{i}": 0.0 for i in range(1, 29)}
        user_signals.update({"V4": v4, "V10": v10, "V14": v14, "V17": v17})

        evaluate_live_transaction(amount_val, time_val, user_signals)

    except ValueError:
        print("\n[Error] Please enter valid numeric values.\n")
