import joblib
from src.preprocessor import TextPreprocessor

def load_artifacts():
    model = joblib.load('best_model.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    preprocessor = TextPreprocessor()
    return model, vectorizer, preprocessor


model, vectorizer, preprocessor = load_artifacts()


def classify_text(text: str):
    if not text or not text.strip():
        return {"label": "", "confidence": 0.0}
    processed = preprocessor.preprocess(text)
    X = vectorizer.transform([processed])
    try:
        probs = model.predict_proba(X)[0]
        classes = model.classes_
        best_idx = probs.argmax()
        return {"label": classes[best_idx], "confidence": float(probs[best_idx])}
    except Exception:
        pred = model.predict(X)[0]
        return {"label": pred, "confidence": 1.0}


if __name__ == '__main__':
    import gradio as gr

    def predict(text):
        res = classify_text(text)
        return f"Label: {res['label']} (confidence: {res['confidence']:.2f})"

    iface = gr.Interface(fn=predict,
                         inputs=gr.Textbox(lines=5, placeholder='Enter document text...'),
                         outputs='text',
                         title='Document Classifier',
                         description='Enter text to classify its sentiment/category using the trained model.')

    iface.launch(server_name='0.0.0.0', server_port=7860)
