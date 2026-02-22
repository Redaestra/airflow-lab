import pandas as pd
import numpy as np
import os
import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

ARTIFACT_PATH = os.path.expanduser('~/airflow/data')
os.makedirs(ARTIFACT_PATH, exist_ok=True)

def download_data_func(**kwargs):
    print("--- Start Downloading ---")
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame
    
    save_path = os.path.join(ARTIFACT_PATH, 'raw_data.csv')
    df.to_csv(save_path, index=False)
    print(f"Data downloaded and saved to {save_path}")

def clear_data_func(**kwargs):
    print("--- Start Preprocessing ---")
    input_path = os.path.join(ARTIFACT_PATH, 'raw_data.csv')
    
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"File {input_path} not found!")
        
    df = pd.read_csv(input_path)
    
    # Очистка (удаляем выбросы по цене)
    df = df[df['MedHouseVal'] < 5.0]
    
    X = df.drop('MedHouseVal', axis=1)
    y = df['MedHouseVal']
    
    # Разбиение
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Сохраняем 4 файла
    X_train.to_csv(os.path.join(ARTIFACT_PATH, 'X_train.csv'), index=False)
    X_test.to_csv(os.path.join(ARTIFACT_PATH, 'X_test.csv'), index=False)
    y_train.to_csv(os.path.join(ARTIFACT_PATH, 'y_train.csv'), index=False)
    y_test.to_csv(os.path.join(ARTIFACT_PATH, 'y_test.csv'), index=False)
    print("Data split and saved.")

def train_model_func(**kwargs):
    print("--- Start Training ---")
    X_train = pd.read_csv(os.path.join(ARTIFACT_PATH, 'X_train.csv'))
    y_train = pd.read_csv(os.path.join(ARTIFACT_PATH, 'y_train.csv'))
    X_test = pd.read_csv(os.path.join(ARTIFACT_PATH, 'X_test.csv'))
    y_test = pd.read_csv(os.path.join(ARTIFACT_PATH, 'y_test.csv'))
    
    # Обучение
    model = RandomForestRegressor(n_estimators=50, max_depth=10, random_state=42)
    model.fit(X_train, y_train.values.ravel())
    
    # Валидация
    preds = model.predict(X_test)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    
    print(f"METRICS: MSE={mse}, R2={r2}")
    
    # Сохранение модели
    model_path = os.path.join(ARTIFACT_PATH, 'model.pkl')
    joblib.dump(model, model_path)
    
    # Сохранение метрик в текстовый файл
    metrics_path = os.path.join(ARTIFACT_PATH, 'metrics.txt')
    with open(metrics_path, 'w') as f:
        f.write(f"MSE: {mse}\n")
        f.write(f"R2: {r2}\n")
    
    print(f"Model saved to {model_path}")