from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np
from textblob import TextBlob
import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

app = FastAPI(title="Fake Review Detection API")

# Load XGBoost model
xgb_model = joblib.load('data/features/xgb_yelp_nlp.pkl')

# Load BERT model
bert_tokenizer = DistilBertTokenizer.from_pretrained('data/features/bert_model')
bert_model = DistilBertForSequenceClassification.from_pretrained('data/features/bert_model')
bert_model.eval()

class ReviewInput(BaseModel):
    text: str
    stars: int

class ReviewOutput(BaseModel):
    trust_score: float
    suspicious: bool
    xgb_score: float
    bert_score: float
    flags: list
    nlp_features: dict

def get_nlp_features(text, stars):
    blob = TextBlob(text)
    return {
        'review_length': len(text),
        'word_count': len(text.split()),
        'exclamation_count': text.count('!'),
        'capital_ratio': sum(1 for c in text if c.isupper()) / max(len(text), 1),
        'first_person_count': len([w for w in text.lower().split() if w in ['i', 'me', 'my', 'we', 'our', 'us']]),
        'superlative_count': len([w for w in text.lower().split() if w in ['best', 'worst', 'amazing', 'terrible', 'perfect', 'horrible', 'fantastic', 'awful']]),
        'sentiment_polarity': blob.sentiment.polarity,
        'sentiment_subjectivity': blob.sentiment.subjectivity,
        'sentiment_star_mismatch': abs(blob.sentiment.polarity - (stars - 3) / 2)
    }

def get_bert_score(text):
    inputs = bert_tokenizer(text, return_tensors='pt', truncation=True, padding=True, max_length=256)
    with torch.no_grad():
        outputs = bert_model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    fake_prob = probs[0][1].item()
    return fake_prob

@app.post("/predict", response_model=ReviewOutput)
def predict_review(review: ReviewInput):
    features = get_nlp_features(review.text, review.stars)

    # XGBoost score
    X = np.array([[features[k] for k in features]])
    xgb_prob = xgb_model.predict_proba(X)[0][1]

    # BERT score
    bert_prob = get_bert_score(review.text)

    # Ensemble: 40% XGBoost, 60% BERT
    ensemble_prob = 0.4 * xgb_prob + 0.6 * bert_prob
    trust = round((1 - ensemble_prob) * 100, 1)

    # Flags
    flags = []
    if features['sentiment_star_mismatch'] > 0.5:
        flags.append("Sentiment doesn't match star rating")
    if features['first_person_count'] > 10:
        flags.append("Excessive first-person pronoun usage")
    if features['superlative_count'] >= 2:
        flags.append("Heavy use of extreme language")
    if features['review_length'] < 50:
        flags.append("Unusually short review")
    if features['exclamation_count'] > 3:
        flags.append("Excessive exclamation marks")
    if features['capital_ratio'] > 0.1:
        flags.append("Excessive capitalization detected")
    if bert_prob > 0.5:
        flags.append("BERT detected deceptive language patterns")

    return ReviewOutput(
        trust_score=trust,
        suspicious=trust < 70,
        xgb_score=round((1 - xgb_prob) * 100, 1),
        bert_score=round((1 - bert_prob) * 100, 1),
        flags=flags,
        nlp_features=features
    )

@app.get("/health")
def health():
    return {"status": "running"}
