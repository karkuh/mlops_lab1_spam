import urllib.request
import zipfile
import os
import pandas as pd

def create_and_save_dataset():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    zip_path = "data/raw/sms.zip"
    
    print("Завантаження архіву...")
    urllib.request.urlretrieve(url, zip_path)
    
    print("Розпакування...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall("data/raw/")
        
    # Читання даних і збереження як CSV
    print("Форматування у CSV...")
    df = pd.read_csv("data/raw/SMSSpamCollection", sep='\t', names=["label", "text"])
    df.to_csv("data/raw/dataset.csv", index=False)
    
    os.remove(zip_path)
    os.remove("data/raw/SMSSpamCollection")
    if os.path.exists("data/raw/readme"):
        os.remove("data/raw/readme")
        
    print(f"Датасет успішно збережено! Розмір: {df.shape}")

if __name__ == "__main__":
    create_and_save_dataset()