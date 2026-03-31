# MLOps Lab 1: Класифікація SMS-спаму
**Автор:** Владислав
**Група:** ТР-51мп
**Дата:** 31 березня 2026 року

## Опис проекту
Цей проект реалізує систему машинного навчання для виявлення спаму в SMS-повідомленнях (на основі датасету SMS Spam Collection). Навчання моделі (Naive Bayes - MultinomialNB) та векторизація тексту (TfidfVectorizer) об'єднані в єдиний scikit-learn Pipeline. Проект використовує DVC для версіонування наборів даних та моделей, а також MLflow для логування та відстеження результатів експериментів.

## Структура проекту
```text
project/
├── .dvc/            # Конфігураційні файли DVC
├── data/
│   └── raw/         # Оригінальний датасет (dataset.csv), версіонується через DVC
├── models/          # Збережені натреновані моделі (pipeline.pkl), версіонуються через DVC
├── src/             # Вихідний код (завантаження даних, тренування, пайплайни, утиліти)
├── .dvcignore       # Файл ігнорування для DVC
├── .gitignore       # Файл ігнорування для Git
├── requirements.txt # Залежності проекту з фіксованими версіями
└── README.md        # Ця документація
```

## Швидкий старт

### Встановлення
```bash
git clone [вставте-ваше-посилання-на-репозиторій]
python -m venv .venv
source .venv/Scripts/activate
pip install -r requirements.txt
```

### Отримання даних
Оскільки дані та моделі версіонуються через DVC, виконайте наступну команду для їх завантаження:
```bash
dvc pull
```

### Тренування
Запуск тренування повного пайплайну:
```bash
python src/models/train_pipeline.py
```
Запуск MLflow UI для перегляду результатів експериментів:
```bash
mlflow ui --port 5000
```

## Результати

### Експерименти
Експерименти проводилися з налаштуванням гіперпараметра згладжування (`alpha`) для моделі `MultinomialNB`.

| Run | Parameters (alpha) | Accuracy | Notes |
|-----|--------------------|----------|-------|
| 1   | 0.1                | ~0.989   | Найкращий результат, оптимальний баланс |
| 2   | 0.5                | ~0.981   | Середнє значення |
| 3   | 1.0                | ~0.967   | Дефолтне значення (baseline) |

### Найкраща модель
- **Параметри:** `alpha = 0.1`
- **Accuracy:** 0.989
- **Run ID:** `70d48d1f65d74fea9d10ee2315d54c1c`

## Використання моделі

```python
from src.utils import load_model_from_file, predict_message

# Завантаження натренованого пайплайну
model = load_model_from_file('models/pipeline.pkl')

# Тестові повідомлення
test_messages = [
    "Hey, are we still meeting tomorrow at 5?",
    "WINNER!! You have been selected to receive a £900 prize reward! Call 09061701461 to claim."
]

# Робимо передбачення
predictions = predict_message(model, test_messages)
print(predictions) 
# Очікуваний результат: ['ham', 'spam']
```

## Troubleshooting
- **Помилка `dvc: command not found`:** Переконайтеся, що ви активували віртуальне середовище перед запуском DVC (`source .venv/Scripts/activate`).
- **Помилка `bad DVC file name ... is git-ignored` під час `dvc add`:** Переконайтеся, що в кореневому `.gitignore` немає правила `data/raw/*`, яке конфліктує з DVC.
- **MLflow UI не відкривається або зависає:** Перевірте, чи не зайнятий порт 5000 іншим застосунком. Спробуйте запустити з іншим портом: `mlflow ui --port 5001`.