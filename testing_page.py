import pandas as pd
df = pd.read_csv(r"C:\Users\HOME\Documents\Final year project implementation\credit_card_fraud(new)\creditcard.csv")

# Features V1–V25
features = [f"V{i}" for i in range(1, 28)] + ["Amount"]
X = df[features]
y = df["Class"]

print("Class distribution:\n", y.value_counts())
print("Fraud ratio:", y.mean())