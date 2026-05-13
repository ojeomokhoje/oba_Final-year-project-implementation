import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import BorderlineSMOTE, KMeansSMOTE

df = pd.read_csv(r"C:\Users\HOME\Documents\Final year project implementation\credit_card_fraud(new)\creditcard.csv")

# Use first 100,000 rows
df = df.iloc[:100000]

# Features V1–V25
features = [f"V{i}" for i in range(1, 28)] + ["Amount"]
X = df[features]
y = df["Class"]

print("Class distribution:\n", y.value_counts())
print("Fraud ratio:", y.mean())

# =========================
# 2. Train-Test Split
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# =========================
# 3. Scaling (fit ONLY on training)
# =========================
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#kmeans smote
#kmeans_smote = KMeansSMOTE(random_state=42)

#X_km, y_km = kmeans_smote.fit_resample(X_train_scaled, y_train)

#print("\nAfter KMeansSMOTE:", np.bincount(y_km))

#model_km = RandomForestClassifier(
#    n_estimators=100,
#    random_state=42,
#    n_jobs=-1
#)

#model_km.fit(X_km, y_km)

#y_pred_km = model_km.predict(X_test_scaled)
#y_proba_km = model_km.predict_proba(X_test_scaled)[:, 1]

#print("\n===== KMeansSMOTE =====")
#print(confusion_matrix(y_test, y_pred_km))
#print(classification_report(y_test, y_pred_km, digits=4))
#print("AUPRC:", average_precision_score(y_test, y_proba_km))

#Borderline SMOTE
border_smote = BorderlineSMOTE(kind='borderline-1', random_state=42)

X_b, y_b = border_smote.fit_resample(X_train_scaled, y_train)

print("\nAfter BorderlineSMOTE:", np.bincount(y_b))
model_b = LogisticRegression(max_iter=1000)
#model_b = RandomForestClassifier(
#    n_estimators=100,
#    random_state=42,
#    n_jobs=-1
#)
model_b.fit(X_b, y_b)

y_pred_b = model_b.predict(X_test_scaled)
y_proba_b = model_b.predict_proba(X_test_scaled)[:, 1]

print("\n===== BorderlineSMOTE =====")
print(confusion_matrix(y_test, y_pred_b))
print(classification_report(y_test, y_pred_b, digits=4))
print("AUPRC:", average_precision_score(y_test, y_proba_b))

#SMOTETomek
from imblearn.combine import SMOTETomek

smote_tomek = SMOTETomek(random_state=42)

X_st, y_st = smote_tomek.fit_resample(X_train_scaled, y_train)

print("\nAfter SMOTETomek:", np.bincount(y_st))
model_st = LogisticRegression(max_iter=1000)

#model_st = RandomForestClassifier(
#    n_estimators=100,
#    random_state=42,
#    n_jobs=-1
#)

model_st.fit(X_st, y_st)

y_pred_st = model_st.predict(X_test_scaled)
y_proba_st = model_st.predict_proba(X_test_scaled)[:, 1]

print("\n===== SMOTETomek =====")
print(confusion_matrix(y_test, y_pred_st))
print(classification_report(y_test, y_pred_st, digits=4))
print("AUPRC:", average_precision_score(y_test, y_proba_st))
