import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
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

log_reg_pipe = Pipeline(steps=[
    ("preprocess", preprocess),
    ("pca", pca),
    ("model", LogisticRegression(max_iter=1000))
])

knn_pipe = Pipeline(steps=[
    ("preprocess", preprocess),
    ("pca", pca),
    ("model", KNeighborsClassifier(n_neighbors=7))
])

log_reg_pipe.fit(X_train, y_train)
y_pred_lr = log_reg_pipe.predict(X_test)
y_proba_lr = log_reg_pipe.predict_proba(X_test)[:, 1]

knn_pipe.fit(X_train, y_train)
y_pred_knn = knn_pipe.predict(X_test)
y_proba_knn = knn_pipe.predict_proba(X_test)[:, 1]

results = {
    "Logistic Regression": {
        "accuracy": accuracy_score(y_test, y_pred_lr),
        "precision": precision_score(y_test, y_pred_lr),
        "recall": recall_score(y_test, y_pred_lr),
        "f1": f1_score(y_test, y_pred_lr),
        "roc_auc": roc_auc_score(y_test, y_proba_lr)
    },
    "KNN": {
        "accuracy": accuracy_score(y_test, y_pred_knn),
        "precision": precision_score(y_test, y_pred_knn),
        "recall": recall_score(y_test, y_pred_knn),
        "f1": f1_score(y_test, y_pred_knn),
        "roc_auc": roc_auc_score(y_test, y_proba_knn)
    }
}

print(pd.DataFrame(results).T)

print("\nConfusion Matrix - Logistic Regression")
print(confusion_matrix(y_test, y_pred_lr))

print("\nConfusion Matrix - KNN")
print(confusion_matrix(y_test, y_pred_knn))

plt.figure(figsize=(6,4))
plt.plot(np.cumsum(log_reg_pipe.named_steps["pca"].explained_variance_ratio_))
plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Explained Variance (95%)")
plt.grid(True)
plt.show()
