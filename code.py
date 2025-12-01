import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

df = pd.read_csv("Bank Customer Churn Prediction.csv")

if "customer_id" in df.columns:
    df = df.drop(columns=["customer_id"])

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
num_cols.remove("churn")
cat_cols = df.select_dtypes(include=["object"]).columns.tolist()

for c in num_cols:
    df[c] = df[c].fillna(df[c].median())

for c in cat_cols:
    df[c] = df[c].fillna(df[c].mode()[0])

X = df.drop(columns=["churn"])
y = df["churn"]

preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(drop="first"), cat_cols),
        ("num", StandardScaler(), num_cols)
    ]
)

pca = PCA(n_components=0.95)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

log_reg_pipeline = Pipeline(steps=[
    ("preprocess", preprocess),
    ("pca", pca),
    ("model", LogisticRegression(max_iter=1000))
])

log_reg_pipeline.fit(X_train, y_train)
y_pred_lr = log_reg_pipeline.predict(X_test)
y_proba_lr = log_reg_pipeline.predict_proba(X_test)[:, 1]

rf_pipeline = Pipeline(steps=[
    ("preprocess", preprocess),
    ("pca", pca),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42))
])

rf_pipeline.fit(X_train, y_train)
y_pred_rf = rf_pipeline.predict(X_test)
y_proba_rf = rf_pipeline.predict_proba(X_test)[:, 1]

def evaluate_model(name, y_test, y_pred, y_proba):
    print(f"\n{name}")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred))
    print("Recall:", recall_score(y_test, y_pred))
    print("F1:", f1_score(y_test, y_pred))
    print("ROC-AUC:", roc_auc_score(y_test, y_proba))
    print("CM:\n", confusion_matrix(y_test, y_pred))

evaluate_model("Logistic Regression", y_test, y_pred_lr, y_proba_lr)
evaluate_model("Random Forest", y_test, y_pred_rf, y_proba_rf)

rf_no_pca = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", RandomForestClassifier(n_estimators=200, random_state=42))
])

rf_no_pca.fit(X_train, y_train)

encoded_cat = rf_no_pca.named_steps["preprocess"].transformers_[0][1].get_feature_names_out(cat_cols)
all_features = list(encoded_cat) + num_cols

importances = rf_no_pca.named_steps["model"].feature_importances_
fi_df = pd.DataFrame({"feature": all_features, "importance": importances})
fi_df = fi_df.sort_values(by="importance", ascending=False)

print("\nTop Features:")
print(fi_df.head(15))

plt.figure(figsize=(10, 6))
plt.barh(fi_df["feature"].head(15)[::-1], fi_df["importance"].head(15)[::-1])
plt.title("Top 15 Feature Importances (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()
