import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.pipeline import Pipeline
import os

def load_data():
    """Завантажує дані з DVC та перетворює мітки на 0 і 1"""
    df = pd.read_csv('data/raw/dataset.csv')
    
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    return df['text'], df['label']

def train_model(alpha_value=1.0):
    """Тренування моделі з MLflow tracking """
    mlflow.set_experiment("sms-spam-classification")
    
    with mlflow.start_run():
        X, y = load_data()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        model = Pipeline([
            ('vectorizer', TfidfVectorizer()),
            ('nb', MultinomialNB(alpha=alpha_value))
        ])
        
        mlflow.log_param("alpha", alpha_value)
        mlflow.log_param("model_type", "MultinomialNB")
        mlflow.log_param("random_state", 42)
        
        model.fit(X_train, y_train)
        
        predictions = model.predict(X_test)
        acc = accuracy_score(y_test, predictions)
        prec = precision_score(y_test, predictions)
        rec = recall_score(y_test, predictions)
        f1 = f1_score(y_test, predictions)
        
        mlflow.log_metrics({
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1_score": f1
        })
        
        mlflow.sklearn.log_model(model, "model")
        
        print(f"Run з alpha={alpha_value} завершено! Accuracy: {acc:.4f}, F1: {f1:.4f}")

if __name__ == "__main__":
    print("Запуск експериментів MLflow...")
    train_model(alpha_value=0.1)
    train_model(alpha_value=0.5)
    train_model(alpha_value=1.0)
    print("Всі експерименти успішно залоговані!")