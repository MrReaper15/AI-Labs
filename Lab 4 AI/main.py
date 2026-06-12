import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, AdaBoostClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc

df = pd.read_csv('processed_sleep_data.csv')

exclude_cols = ['Person ID', 'Sleep Disorder_Insomnia', 'Sleep Disorder_No Disorder', 'Sleep Disorder_Sleep Apnea']
X = df.drop(columns=exclude_cols)
y = df['Sleep Disorder_Sleep Apnea']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

# 1. Random Forest
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, oob_score=True)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
y_proba_rf = rf.predict_proba(X_test)[:, 1]

print(" Random Forest ")
print(f"OOB Score: {rf.oob_score_:.4f}")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred_rf):.4f}")
print(classification_report(y_test, y_pred_rf))

# 2. AdaBoost
ada = AdaBoostClassifier(estimator=DecisionTreeClassifier(max_depth=1, random_state=42),
                         n_estimators=100, learning_rate=1.0, random_state=42)
ada.fit(X_train, y_train)
y_pred_ada = ada.predict(X_test)
y_proba_ada = ada.predict_proba(X_test)[:, 1]

print("\n AdaBoost ")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred_ada):.4f}")
print(classification_report(y_test, y_pred_ada))

# 3. Gradient Boosting
gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
gb.fit(X_train, y_train)
y_pred_gb = gb.predict(X_test)
y_proba_gb = gb.predict_proba(X_test)[:, 1]

print("\n Gradient Boosting ")
print(f"Test Accuracy: {accuracy_score(y_test, y_pred_gb):.4f}")
print(classification_report(y_test, y_pred_gb))

# 4. ROC-кривые
plt.figure(figsize=(8, 6))
for name, proba in [("Random Forest", y_proba_rf), ("AdaBoost", y_proba_ada), ("Gradient Boosting", y_proba_gb)]:
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc_score = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc_score:.3f})")
plt.plot([0, 1], [0, 1], 'k--', label="Случайный классификатор")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC-кривые")
plt.legend()
plt.grid()
plt.show()

# Сравнение
results = pd.DataFrame({
    "Модель": ["Random Forest", "AdaBoost", "Gradient Boosting"],
    "Точность": [accuracy_score(y_test, y_pred_rf), accuracy_score(y_test, y_pred_ada), accuracy_score(y_test, y_pred_gb)]
})
print("\n Сравнение ")
print(results)

# print("Имена всех столбцов:")
# print(df.columns.tolist())
# print("\nПервые 5 строк:")
# print(df.head())
# print("\nИнформация о типах данных:")
# print(df.info())
# print("\nОписательная статистика числовых признаков:")
# print(df.describe())
# print("\nУникальные значения в последнем столбце:")
# print(df.iloc[:, -1].unique())
# print("\nРаспределение предполагаемой целевой переменной:")
# print(df.iloc[:, -1].value_counts())