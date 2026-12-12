"""
Employee Turnover Analytics
Author: ML Developer

This script performs:
- Data quality checks
- EDA & visualization
- Clustering (K-Means)
- Class imbalance handling using SMOTE
- Model training with 5-fold CV
- Model evaluation (ROC, confusion matrix)
- Employee risk segmentation
"""

# =========================
# 1. Import Libraries
# =========================
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

from imblearn.over_sampling import SMOTE

# =========================
# 2. Load Dataset
# =========================
df = pd.read_csv(r'D:\Workspace\Python\SriPythonWorkshop\Simplilearn\resources\HR_comma_sep.csv')

# Normalize column names to avoid KeyError due to case/surrounding spaces
df.columns = df.columns.str.strip().str.lower()

print("Dataset Shape:", df.shape)
print("\nColumns:\n", df.columns.tolist())
print("\nColumn Info:\n")
df.info()

# =========================
# 3. Data Quality Check
# =========================
print("\nMissing Values:\n", df.isnull().sum())

# =========================
# 4. EDA
# =========================

# Correlation Heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap='coolwarm')
plt.title("Heatmap of Correlation Matrix (HR Dataset)")
plt.show()

# Distribution Plots
for col in ['satisfaction_level', 'last_evaluation', 'average_montly_hours']:
    plt.figure()
    sns.histplot(df[col], kde=True)
    plt.title(f"Distribution of {col}")
    plt.show()

#Draw the bar plot of the employee project count of both employees who left and stayed in the organization (use column number_project and hue column left), and give your inferences from the plot
sns.barplot(x='left', y='number_project',data=df, hue='left')
plt.title('Average Projects by left vs. stayed')
plt.xlabel('Number of Projects')
plt.ylabel('Employee Count')
plt.show()

# Draw the bar plot of Project Count vs Left
plt.figure()
sns.countplot(x='number_project', hue='left', data=df)
plt.title("Project Count vs Employee Turnover")
plt.show()

# =========================
# 5. Clustering
# =========================

# Take a defensive copy to avoid SettingWithCopyWarning
left_emp = df[df['left'] == 1][['satisfaction_level', 'last_evaluation']].copy()

kmeans = KMeans(n_clusters=3, random_state=42)
left_emp['cluster'] = kmeans.fit_predict(left_emp)

plt.figure()
sns.scatterplot(
    x='satisfaction_level',
    y='last_evaluation',
    hue='cluster',
    data=left_emp,
    palette='viridis'
)
plt.title("Employee Clusters (Left Employees)")
plt.show()

# =========================
# 6. Preprocessing
# =========================

# Separate categorical & numerical
# Encode any object/category dtype columns to ensure all features are numeric before SMOTE
cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()
# Remove target if accidentally included
if 'left' in cat_cols:
    cat_cols.remove('left')

num_cols = [col for col in df.columns if col not in cat_cols]

# One-hot encode categorical columns if any
if cat_cols:
    df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)
else:
    df_encoded = df.copy()

X = df_encoded.drop('left', axis=1)
y = df_encoded['left']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=123
)

# Keep an unscaled copy of X_test for reporting later
X_test_orig = X_test.copy()

# Ensure all features are numeric (convert if needed) and impute missing values
X_train = X_train.apply(pd.to_numeric, errors='coerce')
X_test = X_test.apply(pd.to_numeric, errors='coerce')

# Impute missing values with column medians from training set
medians = X_train.median()
X_train = X_train.fillna(medians)
X_test = X_test.fillna(medians)

# Scale features before SMOTE (recommended)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# 7. Handle Imbalance (SMOTE)
# =========================
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train_scaled, y_train)

print("Before SMOTE:", y_train.value_counts())
print("After SMOTE:", y_train_sm.value_counts())

# =========================
# 8. Model Training with CV
# =========================

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(),
    "Gradient Boosting": GradientBoostingClassifier()
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = {}

for name, model in models.items():
    print(f"\n===== {name} =====")

    y_pred = cross_val_predict(model, X_train_sm, y_train_sm, cv=cv)

    print(classification_report(y_train_sm, y_pred))

    results[name] = model

# =========================
# 9. ROC Curve
# =========================
plt.figure()

for name, model in models.items():
    model.fit(X_train_sm, y_train_sm)
    # Use scaled test set for predictions
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")

plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.show()

# =========================
# 10. Confusion Matrix
# =========================
for name, model in models.items():
    model.fit(X_train_sm, y_train_sm)
    # Use scaled test set for predictions
    y_pred = model.predict(X_test_scaled)

    print(f"\n{name} Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

# =========================
# 11. Best Model Selection
# =========================
best_model = GradientBoostingClassifier()
best_model.fit(X_train_sm, y_train_sm)

# =========================
# 12. Probability Prediction
# =========================
# Use scaled test set for final probability predictions
y_prob = best_model.predict_proba(X_test_scaled)[:, 1]


# =========================
# 13. Risk Segmentation
# =========================
def categorize_risk(prob):
    if prob < 0.2:
        return "Safe Zone"
    elif prob < 0.6:
        return "Low Risk"
    elif prob < 0.9:
        return "Medium Risk"
    else:
        return "High Risk"


# For reporting, keep an unscaled/original feature copy
risk_df = X_test_orig.copy()
risk_df['probability'] = y_prob
risk_df['risk_category'] = risk_df['probability'].apply(categorize_risk)

print("\nRisk Distribution:\n", risk_df['risk_category'].value_counts())

# =========================
# 14. Retention Strategy
# =========================
print("""
Retention Strategies:

Safe Zone:
- Maintain engagement
- Provide growth opportunities

Low Risk:
- Monitor satisfaction
- Offer incentives and recognition



Medium Risk:
- Conduct 1-on-1 meetings
- Adjust workload/projects

High Risk:
- Immediate HR intervention
- Salary revision / promotion
- Role change or retention bonus
""")