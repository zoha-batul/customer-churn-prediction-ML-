import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import recall_score, f1_score
from sklearn.metrics import roc_auc_score, roc_curve
import joblib


data = pd.read_csv("data/customer_churn.csv")

print(data.head())

print(data.columns.tolist())
print(data.shape)

print(data.info())
print(data["TotalCharges"].unique()[:20])
print(data["Churn"].value_counts())
data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")

print(data["TotalCharges"].dtype)
print(data["TotalCharges"].isna().sum())
data = data.dropna(subset=["TotalCharges"])

print(data.shape)
print("Duplicate rows:", data.duplicated().sum())

data = data.drop("customerID", axis=1)

print(data.shape)
print(data.columns.tolist())

print(data.nunique())

X = data.drop("Churn", axis=1)
y = data["Churn"]

print("Features:", X.shape)
print("Target:", y.shape)

y = y.map({"No": 0, "Yes": 1})

print(y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)

y = y.map({"No": 0, "Yes": 1})
numeric_features = X.select_dtypes(include=["int64", "float64"]).columns
categorical_features = X.select_dtypes(include=["object"]).columns

print("Numerical features:", numeric_features.tolist())
print("Categorical features:", categorical_features.tolist())

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ],
    remainder="passthrough"
)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000,
            class_weight="balanced",
            random_state=420))
])

model.fit(X_train, y_train)

print("Model training completed successfully!")
y_pred = model.predict(X_test)

y_prob = model.predict_proba(X_test)[:, 1]

roc_auc = roc_auc_score(y_test, y_prob)

print("Logistic Regression ROC-AUC:", roc_auc)

print("Model training completed successfully!")
print(y_pred[:20])

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Accuracy percentage:", accuracy * 100)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Stayed", "Churned"],
    yticklabels=["Stayed", "Churned"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Customer Churn Confusion Matrix")
plt.show()

rf_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42
    ))
])

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_prob = rf_model.predict_proba(X_test)[:, 1]

rf_roc_auc = roc_auc_score(y_test, rf_prob)

print("Random Forest ROC-AUC:", rf_roc_auc)

print("\nRandom Forest Results:")
print(classification_report(y_test, rf_pred))

rf_accuracy = accuracy_score(y_test, rf_pred)
print("Random Forest Accuracy:", rf_accuracy)
print("\nMODEL COMPARISON")
print("Logistic Regression Accuracy:", accuracy)
print("Random Forest Accuracy:", rf_accuracy)
lr_recall = recall_score(y_test, y_pred)
rf_recall = recall_score(y_test, rf_pred)

lr_f1 = f1_score(y_test, y_pred)
rf_f1 = f1_score(y_test, rf_pred)

print("\nCHURN MODEL COMPARISON")
print("Logistic Regression - Recall:", lr_recall)
print("Random Forest - Recall:", rf_recall)

print("Logistic Regression - F1 Score:", lr_f1)
print("Random Forest - F1 Score:", rf_f1)
lr_fpr, lr_tpr, _ = roc_curve(y_test, y_prob)
rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_prob)

plt.figure(figsize=(7, 5))

plt.plot(lr_fpr, lr_tpr, label="Logistic Regression")
plt.plot(rf_fpr, rf_tpr, label="Random Forest")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Customer Churn Prediction")
plt.legend()
plt.show()
feature_names = model.named_steps["preprocessor"].get_feature_names_out()

print("\nNumber of features:", len(feature_names))
print("\nFeature names:")
print(feature_names)
coefficients = model.named_steps["classifier"].coef_[0]

feature_importance = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

feature_importance["Absolute_Coefficient"] = feature_importance["Coefficient"].abs()

feature_importance = feature_importance.sort_values(
    by="Absolute_Coefficient",
    ascending=False
)

print("\nTop 15 Features Influencing Churn:")
print(feature_importance.head(15))
plt.figure(figsize=(10, 6))

top_features = feature_importance.head(15).sort_values(
    by="Coefficient"
)

plt.barh(
    top_features["Feature"],
    top_features["Coefficient"]
)

plt.xlabel("Coefficient")
plt.ylabel("Feature")
plt.title("Top Features Influencing Customer Churn")

plt.tight_layout()
plt.show()
print("\nFINAL MODEL SELECTION")
print("Selected Model: Logistic Regression")
print("Reason: Higher churn recall and ROC-AUC")
print("Churn Recall:", lr_recall)
print("ROC-AUC:", roc_auc)

joblib.dump(model, "customer_churn_model.pkl")

print("\nFinal model saved successfully! ✅")