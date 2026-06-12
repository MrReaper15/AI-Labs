#1. Загрузить данные с Kaggle – выбрать датасет (например, Титаник)
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv('Sleep_health_and_lifestyle_dataset.csv')

print("Данные загружены, первые 5 строк: ")
print(df.head())


#2. Вывести с помощью python данные из датасета на экран
print("\nИнформация о датасете:")
df.info()

print("\nСтатистическое описание числовых столбцов:")
print(df.describe())

print("\nНазвания всех столбцов:")
print(df.columns.tolist())


#3. Получить количество пропущенных значений для каждого столбца в датасетах
missing = df.isnull().sum()
print("\nПропущенные значения по столбцам:")
print(missing[missing > 0])


#4. Заполнить пропущенные значения в датасете модой/медианой/средним значением и показать, что они действительно были заполнены
print("\nУникальные значения в Sleep Disorder до заполнения:")
print(df['Sleep Disorder'].value_counts(dropna=False))

# Заполняем пропуски строкой 'No Disorder'
df['Sleep Disorder'] = df['Sleep Disorder'].fillna('No Disorder')

print(f"\nСтолбец Sleep Disorder заполнен значением 'No Disorder'")
print("\nПропуски после заполнения:")
print(df.isnull().sum())   # проверяем, что пропусков больше нет

#!!!
#5. Провести нормализацию данных
numeric_cols = ['Age', 'Sleep Duration', 'Quality of Sleep',
                'Physical Activity Level', 'Stress Level',
                'Heart Rate', 'Daily Steps']

print("\nЧисловые столбцы для нормализации:", numeric_cols)

scaler = MinMaxScaler()                      # создаём объект нормализатора
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])  # применяем нормализацию

print("\nПервые 5 строк после нормализации (только числовые столбцы):")
print(df[numeric_cols].head())


#6. Провести преобразование категориальных данных так, чтобы в будущем это не привело к переобучению модели машинного обучения
#и датасет имел удобоваримый вид
categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
print("\nКатегориальные столбцы:", categorical_cols)

df_encoded = pd.get_dummies(df, columns=categorical_cols, drop_first=False)

print("\nРазмер исходного DataFrame:", df.shape)
print("Размер после:", df_encoded.shape)

print("\nПервые 5 строк после:")
print(df_encoded.head())


print(df)

df_encoded.to_csv("processed_sleep_data.csv", index=False)
print("\nОбработанные данные сохранены в файл 'processed_sleep_data.csv'")
#матрица корреляции,