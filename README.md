# Social Mind

**Context-aware, mood-adaptive content recommendation system for social media**
Built for TEKNOFEST's N'Sosyal Innovation Competition (Social AI theme), 2026.

## Team
Maryam & Ahlam — AI Engineering

## Project Summary
Social Mind is a Social AI-based adaptive recommendation algorithm for NSosyal. Rather than reacting to negative content with a blunt swap to generic positive content, the system:

1. Analyzes the **topic and emotional context** of content a user engages with (e.g., academic stress, relationship difficulties, anxiety about the future)
2. Combines this with **behavioral signals** (viewing duration, repeated topic engagement, time of use — with particular attention to late-night usage, ~23:00–02:00)
3. Gradually shifts subsequent recommendations toward context-appropriate, constructive content — without an abrupt or disruptive feed change

The system does not diagnose psychological or medical conditions. It aims to reduce continued exposure to emotionally distressing content and create a more supportive digital browsing environment.

## Tech Stack
- **Language:** Python (primary), R (statistical analysis)
- **Sentiment/context model:** BERTurk-Social (Turkish, social-media-tuned language model)
- **Dataset:** [Winvoker Turkish Sentiment Analysis Dataset](https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset) (492,782 labeled sentences)
- **Prototype interface:** Streamlit
- **Behavioral data:** Simulated (real NSosyal usage data not available to the team — clearly disclosed as such in the technical report)

## Repository Structure
```
├── data/
│   └── prepare_data.py       # Loads + cleans + splits the Winvoker dataset
├── model/
│   ├── sentiment_model.py    # BERTurk-Social fine-tuning
│   └── evaluate.py           # Test-set evaluation (accuracy, precision, recall, F1)
├── notebooks/                # Exploratory analysis
├── requirements.txt
└── README.md
```

## Setup
```bash
pip install -r requirements.txt
python data/prepare_data.py
python model/sentiment_model.py
python model/evaluate.py
```

## Results

BERTurk-Social (`YSKartal/berturk-social-5m`) fine-tuned for 4 epochs on the Winvoker Turkish Sentiment dataset (307,238 train / 65,837 validation / 65,837 test rows, 70/15/15 split). Best checkpoint selected by validation F1 (epoch 3). Metrics below are on the held-out **test set** (never seen during training):

| Metric (weighted avg) | Score |
|---|---|
| Accuracy | 0.9565 |
| Precision | 0.9552 |
| Recall | 0.9565 |
| F1-score | 0.9553 |

Per-class breakdown:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Negative | 0.8651 | 0.7535 | 0.8054 | 7,581 |
| Neutral | 0.9971 | 0.9971 | 0.9971 | 23,046 |
| Positive | 0.9472 | 0.9736 | 0.9602 | 35,210 |

**Note:** the negative class is the weakest, with notably lower recall (0.75) — it's also the smallest class in the dataset (7,581 of 65,837 test rows, ~11.5%), and most of its errors are misclassified as positive (1,854 of 7,581). Since detecting negative/distressing content correctly is central to Social Mind's purpose, this class imbalance is worth addressing in future work (e.g. class weighting or oversampling) rather than optimizing for overall accuracy alone.

## Status
🚧 Prototype in active development for TEKNOFEST N'Sosyal Innovation Competition, Technical Report stage (Aug 2026).

## Competition
[TEKNOFEST N'Sosyal Innovation Competition](https://www.teknofest.org/en/competitions/nsosyal-innovation-competition/)
