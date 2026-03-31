from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

def create_pipeline(alpha_value=0.1, max_features=None):
    """
    Створення ML Pipeline для класифікації тексту.
    """
    pipeline = Pipeline([
        ('vectorizer', TfidfVectorizer(max_features=max_features)),
        ('classifier', MultinomialNB(alpha=alpha_value))
    ])
    return pipeline

if __name__ == "__main__":
    pipe = create_pipeline()
    print("Кроки пайплайну:", pipe.named_steps.keys())