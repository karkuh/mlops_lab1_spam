import pickle

def load_model_from_file(path):
    with open(path, 'rb') as f:
        model = pickle.load(f)
    return model

def predict_message(model, text_list):
    predictions = model.predict(text_list)
    return ['spam' if pred == 1 else 'ham' for pred in predictions]