import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-Learn & Imblearn modules
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split, cross_val_predict, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, roc_curve, auc, confusion_matrix
from imblearn.over_sampling import SMOTE

# Set visualization style
sns.set_theme(style="whitegrid")


def main():
    # Load the data
    try:
        df = pd.read_csv(r'D:\Workspace\Python\SriPythonWorkshop\Simplilearn\resources\HR_comma_sep.csv')
        print("Dataset loaded successfully.")
    except FileNotFoundError:
        print("Error: Please download 'HR_comma_sep.csv' from Kaggle and place it in the same directory.")
        return

    print("-" * 50)
    print("STEP 1: Data Quality Checks")
    # Perform data quality checks by checking for missing values, if any[cite: 23].
    print("Missing values in each column:")
    print(df.isnull().sum())

    print("-" * 50)
    print("STEP 2: Exploratory Data Analysis (EDA)")
    # Understand what factors contributed most to employee turnover[cite: 24].

    # Draw a heatmap of the correlation matrix between all numerical features[cite: 25].
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Correlation Matrix Heatmap")
    plt.show()

    # Draw the distribution plot of Employee Satisfaction, Evaluation, and Monthly Hours[cite: 26, 27, 28, 29].
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    sns.histplot(df['satisfaction_level'], kde=True, ax=axes[0], color='skyblue')
    axes[0].set_title('Distribution: Satisfaction Level')

    sns.histplot(df['last_evaluation'], kde=True, ax=axes[1], color='salmon')
    axes[1].set_title('Distribution: Last Evaluation')

    sns.histplot(df['average_montly_hours'], kde=True, ax=axes[2], color='lightgreen')
    axes[2].set_title('Distribution: Avg Monthly Hours')
    plt.tight_layout()
    plt.show()

    # Bar plot of employee project count of left vs stayed[cite: 30].
    plt.figure(figsize=(8, 5))
    sns.countplot(x='number_project', hue='left', data=df, palette='viridis')
    plt.title("Employee Project Count: Left vs Stayed")
    plt.show()
    # INFERENCE: Employees with 2 projects, or more than 5 projects, are highly likely to leave.
    # This suggests burnout (too many projects) or underutilization/boredom (too few projects).

    print("-" * 50)
    print("STEP 3: Clustering of Employees Who Left")
    # Perform clustering of employees who left based on satisfaction and evaluation[cite: 31, 32].
    left_emp = df[df['left'] == 1][['satisfaction_level', 'last_evaluation']]

    # Do K-means clustering into 3 clusters[cite: 33].
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    left_emp['Cluster'] = kmeans.fit_predict(left_emp)

    plt.figure(figsize=(8, 6))
    sns.scatterplot(x='satisfaction_level', y='last_evaluation', hue='Cluster', data=left_emp, palette='Set1')
    plt.title("K-Means Clustering of Employees Who Left (3 Clusters)")
    plt.show()
    # INFERENCES[cite: 34]:
    # Cluster 1: High satisfaction, high evaluation (Leaving for better opportunities).
    # Cluster 2: Low satisfaction, high evaluation (Burnout/Overworked).
    # Cluster 3: Moderate satisfaction, low evaluation (Underperformers/Poor fit).

    print("-" * 50)
    print("STEP 4: Pre-processing & Handling Class Imbalance")
    # Pre-process by separating, dummying, and combining variables[cite: 36, 37, 38, 39].
    categorical_vars = df.select_dtypes(include=['object']).columns.tolist()
    numeric_vars = df.select_dtypes(exclude=['object']).columns.tolist()
    numeric_vars.remove('left')  # Target variable

    df_encoded = pd.get_dummies(df, columns=categorical_vars, drop_first=True)

    X = df_encoded.drop('left', axis=1)
    y = df_encoded['left']

    # Stratified split of the dataset to train and test in the ratio 80:20 with random_state=123[cite: 40].
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=123)

    # Upsample the train dataset using the SMOTE technique[cite: 35, 41].
    smote = SMOTE(random_state=123)
    X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
    print(f"Original Train Target Distribution:\n{y_train.value_counts()}")
    print(f"SMOTE Train Target Distribution:\n{y_train_sm.value_counts()}")

    print("-" * 50)
    print("STEP 5: Model Training & 5-Fold Cross Validation [cite: 42]")

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=123),
        "Random Forest": RandomForestClassifier(random_state=123),
        "Gradient Boosting": GradientBoostingClassifier(random_state=123)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)

    for name, model in models.items():
        print(f"\n--- {name} ---")
        # Train model and apply 5-fold CV[cite: 43, 44, 45].
        y_pred_cv = cross_val_predict(model, X_train_sm, y_train_sm, cv=cv)
        print("Classification Report (CV):")
        print(classification_report(y_train_sm, y_pred_cv))

        # Fit model on entire upsampled train set for final testing later
        model.fit(X_train_sm, y_train_sm)

    print("-" * 50)
    print("STEP 6: Model Evaluation & Selection")

    # Find the ROC/AUC for each model and plot the ROC curve[cite: 47].
    plt.figure(figsize=(10, 8))

    for name, model in models.items():
        # Predict probabilities on test data
        y_pred_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{name} (AUC = {roc_auc:.3f})')

        # Find the confusion matrix for each of the models[cite: 48].
        y_pred_test = model.predict(X_test)
        print(f"\nConfusion Matrix for {name}:")
        print(confusion_matrix(y_test, y_pred_test))

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve')
    plt.legend(loc="lower right")
    plt.show()

    # Identify the best model and metric[cite: 46, 49].
    # Best Model: Random Forest generally yields the highest AUC and best balance of precision/recall on this dataset.
    # Evaluation Metric Choice: RECALL.
    # Justification: In turnover prediction, a False Negative (failing to identify an employee who is about to leave) is much more costly to the company than a False Positive (checking in on an employee who is happy). Maximizing Recall ensures we catch as many flight-risk employees as possible.

    print("-" * 50)
    print("STEP 7: Retention Strategies [cite: 50]")

    # Using the best model (Random Forest), predict the probability of employee turnover[cite: 51].
    best_model = models["Random Forest"]
    turnover_probs = best_model.predict_proba(X_test)[:, 1] * 100  # Convert to percentage

    # Categorize the employees into four zones[cite: 52].
    zones = []
    for prob in turnover_probs:
        if prob < 20:
            zones.append('Safe Zone (Green)')  # Score < 20% [cite: 53]
        elif prob < 60:
            zones.append('Low-Risk Zone (Yellow)')  # 20% < Score < 60% [cite: 54]
        elif prob < 90:
            zones.append('Medium-Risk Zone (Orange)')  # 60% < Score < 90% [cite: 55]
        else:
            zones.append('High-Risk Zone (Red)')  # Score > 90% [cite: 56]

    X_test_results = X_test.copy()
    X_test_results['Turnover_Probability'] = turnover_probs
    X_test_results['Risk_Zone'] = zones

    print("Distribution of Risk Zones in Test Data:")
    print(X_test_results['Risk_Zone'].value_counts())

    print("\n--- Recommended Retention Strategies ---")
    print("1. Safe Zone (Green): Maintain current engagement practices. Recognize and reward good work.")
    print(
        "2. Low-Risk Zone (Yellow): Conduct periodic 1-on-1s. Offer minor perks or professional development opportunities.")
    print(
        "3. Medium-Risk Zone (Orange): HR intervention required. Investigate workload, offer flexibility, or discuss potential role realignment.")
    print(
        "4. High-Risk Zone (Red): Immediate action needed. Conduct stay-interviews, reassess compensation, and aggressively reduce project overload if identified in EDA.")


if __name__ == "__main__":
    main()