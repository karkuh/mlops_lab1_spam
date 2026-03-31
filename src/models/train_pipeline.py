import os
import pickle
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from pipeline import create_pipeline

def load_data():
    df = pd.read_csv('data/raw/dataset.csv')
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    return df['text'], df['label']

def train_pipeline():
    mlflow.set_experiment("pipeline-spam-experiment")
    
    with mlflow.start_run():
        X, y = load_data()
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        pipeline = create_pipeline(alpha_value=0.1)
        
        print("Виконується Cross-Validation (5 fold)...")
        cv_scores = cross_val_score(pipeline, X_train, y_train, cv=5, scoring='accuracy')
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()
        
        print("Тренування фінальної моделі...")
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_test)
        metrics = {
            "test_accuracy": accuracy_score(y_test, y_pred),
            "test_precision": precision_score(y_test, y_pred),
            "test_recall": recall_score(y_test, y_pred),
            "test_f1": f1_score(y_test, y_pred),
            "cv_accuracy_mean": cv_mean,
            "cv_accuracy_std": cv_std
        }
        
        mlflow.log_params({"alpha": 0.1, "random_state": 42})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(pipeline, "pipeline_model")
        
        os.makedirs('models', exist_ok=True)
        model_path = 'models/pipeline.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(pipeline, f)
            
        print(f"Пайплайн натреновано та збережено у {model_path}!")
        print(f"Test Accuracy: {metrics['test_accuracy']:.4f} | CV Mean: {cv_mean:.4f}")

if __name__ == "__main__":
    train_pipeline()