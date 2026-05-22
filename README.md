# Fake Review Detection System

End-to-end ML system that detects fraudulent reviews using an ensemble of NLP, behavioral analysis, and graph-based anomaly detection.

## Results
| Model | Dataset | F1 Score |
|-------|---------|----------|
| XGBoost (TF-IDF + hand-crafted) | Ott Corpus | 82% |
| DistilBERT fine-tuned | Ott Corpus | 88% |
| XGBoost (NLP features) | Yelp 500K | 80% |
| XGBoost (NLP + Graph) | Yelp 50K | 84% |

## Architecture
