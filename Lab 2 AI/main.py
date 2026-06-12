import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, LabelEncoder
from sklearn.metrics import mean_squared_error, mean_absolute_error, root_mean_squared_error
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score, classification_report

df = pd.read_csv('../Lab 1 AI/processed_sleep_data.csv')
print("Данные загружены. Первые 5 строк:")
print(df.head())

# 1. Разделить датасет, подготовленный на первой лабораторной работе, на обучающую и тестовую выборки

# Для регрессии (целевая: Quality of Sleep)
# Все столбцы, которые не являются целевыми для регрессии и не относятся к Sleep Disorder
reg_features = [col for col in df.columns if col not in ['Quality of Sleep'] and not col.startswith('Sleep Disorder_')]
X_reg = df[reg_features]
y_reg = df['Quality of Sleep']

# Разделение
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.2, random_state=42
)

# Для классификации (целевая: Sleep Disorder, восстановленная из бинарных столбцов)
# Находим все столбцы, которые начинаются с 'Sleep Disorder_'
sleep_disorder_cols = [col for col in df.columns if col.startswith('Sleep Disorder_')]
# Восстанавливаем метку класса
def get_sleep_disorder(row):
    for col in sleep_disorder_cols:
        if row[col] == 1:
            return col.replace('Sleep Disorder_', '')
    return None

df['Sleep_Disorder_Label'] = df.apply(get_sleep_disorder, axis=1)
print("\nРаспределение восстановленных меток:")
print(df['Sleep_Disorder_Label'].value_counts())

# Кодируем метки в числа
le = LabelEncoder()
y_class = le.fit_transform(df['Sleep_Disorder_Label'])
class_names = le.classes_

# Признаки для классификации – все столбцы, кроме целевых и тех, что связаны со Sleep Disorder
class_features = [col for col in df.columns if col not in sleep_disorder_cols + ['Sleep_Disorder_Label', 'Quality of Sleep']]
X_class = df[class_features]

# Разделение с сохранением пропорций классов
X_train_cl, X_test_cl, y_train_cl, y_test_cl = train_test_split(
    X_class, y_class, test_size=0.2, random_state=42, stratify=y_class
)

print(f"\nРегрессия: обучающая {X_train_reg.shape[0]}, тестовая {X_test_reg.shape[0]}")
print(f"Классификация: обучающая {X_train_cl.shape[0]}, тестовая {X_test_cl.shape[0]}")
print(f"Классы: {class_names}")

# 2. Решить задачу регрессии для одного из непрерывных признаков в датасете
print("2. РЕШЕНИЕ ЗАДАЧИ РЕГРЕССИИ (предсказание Quality of Sleep)")

# Обучаем модель линейной регрессии
linear_model = LinearRegression()
linear_model.fit(X_train_reg, y_train_reg)

# Делаем предсказания на тестовой выборке
y_pred_lin = linear_model.predict(X_test_reg)

print("\nМодель линейной регрессии обучена.")
print(f"Коэффициенты модели: {linear_model.coef_[:5]}...")  # показываем первые 5 коэффициентов
print(f"Свободный член (intercept): {linear_model.intercept_:.4f}")

# 3. Оценить работу регрессионной модели
print("3. ОЦЕНКА РАБОТЫ РЕГРЕССИОННОЙ МОДЕЛИ")

# Вычисляем метрики качества
mse_lin = mean_squared_error(y_test_reg, y_pred_lin)
rmse_lin = root_mean_squared_error(y_test_reg, y_pred_lin)
mae_lin = mean_absolute_error(y_test_reg, y_pred_lin)

print("\nМетрики линейной регрессии")
print(f"MSE  (Mean Squared Error)      : {mse_lin:.4f}")
print(f"RMSE (Root Mean Squared Error) : {rmse_lin:.4f}")
print(f"MAE  (Mean Absolute Error)     : {mae_lin:.4f}")

# Анализ качества
print("\n Анализ качества модели")
if rmse_lin < 0.1:
    print("RMSE меньше 0.1 - модель показывает хорошие результаты!")
elif rmse_lin < 0.2:
    print("RMSE в диапазоне 0.1-0.2 - результаты приемлемые, но можно улучшить.")
else:
    print("RMSE больше 0.2 - результаты плохие, требуется улучшение модели.")

print(f"\nПояснение: целевая переменная (Quality of Sleep) нормализована в диапазоне [0, 1].")
print(
    f"Средняя абсолютная ошибка составляет {mae_lin:.4f}, что означает, что модель ошибается в среднем на {mae_lin * 100:.2f}% от максимального значения.")

# 4. РЕШИТЬ ЗАДАЧУ КЛАССИФИКАЦИИ
print("4. РЕШЕНИЕ ЗАДАЧИ КЛАССИФИКАЦИИ (предсказание Sleep Disorder)")

# Обучаем модель логистической регрессии (без multi_class, используем solver='lbfgs')
logreg = LogisticRegression(solver='lbfgs', max_iter=1000, random_state=42)
logreg.fit(X_train_cl, y_train_cl)

# Делаем предсказания на тестовой выборке
y_pred_log = logreg.predict(X_test_cl)

print(y_pred_log)
print("\nМодель логистической регрессии обучена.")
print(f"Количество классов: {len(class_names)}")
print(f"Классы: {class_names}")

# 5. ОЦЕНИТЬ РАБОТУ КЛАССИФИКАЦИОННОЙ МОДЕЛИ
print("5. ОЦЕНКА РАБОТЫ КЛАССИФИКАЦИОННОЙ МОДЕЛИ")

# Вычисляем метрики качества
accuracy = accuracy_score(y_test_cl, y_pred_log)
cm = confusion_matrix(y_test_cl, y_pred_log)
precision = precision_score(y_test_cl, y_pred_log, average='weighted')
recall = recall_score(y_test_cl, y_pred_log, average='weighted')
f1 = f1_score(y_test_cl, y_pred_log, average='weighted')

print("\nМетрики классификации")
print(f"Accuracy  (общая точность)    : {accuracy:.4f} = {accuracy*100:.2f}%")
print(f"Precision (средняя точность)  : {precision:.4f}")
print(f"Recall    (средняя полнота)   : {recall:.4f}")
print(f"F1-score  (средняя)           : {f1:.4f}")

# Анализ качества
print("\nАнализ качества модели")
if accuracy > 0.9:
    print("Модель правильно классифицирует более 90% объектов.")
elif accuracy > 0.8:
    print("Модель правильно классифицирует более 80% объектов.")
elif accuracy > 0.7:
    print("Модель правильно классифицирует более 70% объектов.")
else:
    print("Требуется улучшение. Точность модели ниже 70%.")

#функции потерь; разобраться