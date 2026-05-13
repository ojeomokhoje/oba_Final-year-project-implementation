import pandas as pd
credit_fraud_dataset = pd.read_csv(r"C:\Users\HOME\Documents\Final year project implementation\credit card fraud\credit_card_fraud_10k.csv")
#print(credit_fraud_dataset.head())
#fraud_detection = pd.read_csv(r"C:\Users\HOME\Documents\Final year project implementation\fraud detection\Fraud Detection Transactions Dataset.csv")
#print(fraud_detection.head())
if "merchant_category" in credit_fraud_dataset.columns:
    credit_fraud_dataset["merchant_category"] = pd.Categorical(
        credit_fraud_dataset["merchant_category"]
    ).codes
X = credit_fraud_dataset.drop("is_fraud", axis=1)
y = credit_fraud_dataset["is_fraud"]
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
adasyn = ADASYN(random_state=42)
X_train_adasyn, y_train_adasyn = adasyn.fit_resample(X_train, y_train)
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
from sklearn.ensemble import RandomForestClassifier
smote_model = RandomForestClassifier(random_state=42)
smote_model.fit(X_train_smote, y_train_smote)
predictions_smote = smote_model.predict(X_test)
adasyn_model = RandomForestClassifier(random_state=42)
adasyn_model.fit(X_train_adasyn, y_train_adasyn)
predictions_adasyn = adasyn_model.predict(X_test)
from sklearn.metrics import classification_report
print(classification_report(y_test, predictions_smote))
print(classification_report(y_test, predictions_adasyn))
