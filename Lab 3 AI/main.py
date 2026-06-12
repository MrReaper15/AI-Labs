import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.metrics import roc_curve, roc_auc_score, classification_report, confusion_matrix

df = pd.read_csv('processed_sleep_data.csv')
print("Размер датасета:", df.shape)
print("Первые 5 строк:\n", df.head())

feature_columns = [col for col in df.columns if col not in ['Sleep Duration', 'Sleep Disorder_Insomnia', 'Sleep Disorder_No Disorder', 'Sleep Disorder_Sleep Apnea']]

X = df[feature_columns].copy()
# Убедимся, что X не содержит целевых столбцов
print("Признаки (X) размерность:", X.shape)

# 2. Регрессия: предсказание Sleep Duration
y_reg = df['Sleep Duration']

# (70/30)
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.3, random_state=42
)

regressor = DecisionTreeRegressor(max_depth=5, random_state=42)
regressor.fit(X_train_reg, y_train_reg)

y_pred_reg = regressor.predict(X_test_reg)
mse = mean_squared_error(y_test_reg, y_pred_reg)
mae = mean_absolute_error(y_test_reg, y_pred_reg)
r2 = r2_score(y_test_reg, y_pred_reg)

print("\n Регрессия (предсказание Sleep Duration)")
print(f"MSE: {mse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R²: {r2:.4f}")

plt.figure(figsize=(20, 10))
plot_tree(regressor, max_depth=3, feature_names=X.columns,
          filled=True, rounded=True, fontsize=8)
plt.title("Дерево решений для регрессии (Sleep Duration, глубина 3)")
plt.show()

plt.figure(figsize=(6,6))
plt.scatter(y_test_reg, y_pred_reg, alpha=0.4, edgecolors='k')
plt.plot([y_test_reg.min(), y_test_reg.max()],
         [y_test_reg.min(), y_test_reg.max()], 'r--', lw=2)
plt.xlabel("Истинная длительность сна")
plt.ylabel("Предсказанная длительность сна")
plt.title("Регрессия: предсказание vs истина")
plt.tight_layout()
plt.show()

# 3. Классификация: бинарная (есть ли нарушение сна)
df['Disorder_Present'] = (df['Sleep Disorder_Insomnia'] + df['Sleep Disorder_Sleep Apnea']) > 0
y_clf = df['Disorder_Present'].astype(int)

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X, y_clf, test_size=0.3, random_state=42, stratify=y_clf
)

classifier = DecisionTreeClassifier(max_depth=4, min_samples_leaf=5, random_state=42)
classifier.fit(X_train_clf, y_train_clf)

# Предсказание меток и вероятностей
y_pred_clf = classifier.predict(X_test_clf)
y_proba = classifier.predict_proba(X_test_clf)[:, 1]

print("\nКлассификация (наличие нарушения сна)")
print(classification_report(y_test_clf, y_pred_clf, target_names=['Нет нарушения', 'Есть нарушение']))
print("Матрица ошибок:\n", confusion_matrix(y_test_clf, y_pred_clf))

# ROC-кривая и AUC
fpr, tpr, thresholds = roc_curve(y_test_clf, y_proba)
auc = roc_auc_score(y_test_clf, y_proba)

plt.figure(figsize=(7,5))
plt.plot(fpr, tpr, label=f'ROC-кривая (AUC = {auc:.3f})', linewidth=2)
plt.plot([0,1], [0,1], 'k--', label='Случайный классификатор')
plt.xlim([0,1])
plt.ylim([0,1])
plt.xlabel('False Positive Rate (FPR) = 1 - Специфичность')
plt.ylabel('True Positive Rate (TPR) = Чувствительность')
plt.title('ROC-кривая для дерева решений (наличие нарушения сна)')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.show()

plt.figure(figsize=(20,12))
plot_tree(classifier, max_depth=3, feature_names=X.columns,
          class_names=['Нет нарушения', 'Есть нарушение'],
          filled=True, rounded=True, fontsize=8)
plt.title("Дерево решений для классификации (глубина 3)")
plt.show()

