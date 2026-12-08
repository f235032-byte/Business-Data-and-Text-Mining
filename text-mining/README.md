# Multilingual Sentiment Analysis and Analytical Dashboard

This folder contains the source code for a Python Text Mining project that analyses French and German hotel reviews and predicts rating-derived sentiment labels: Negative, Neutral, and Positive.

## Included

- `app/`: PyQt5 desktop dashboard and local analytics/inference backend.
- `scripts/`: review cleaning, exploratory data analysis, TF-IDF/cosine similarity, model tuning and evaluation.
- `docs/Viva_Guide.md`: viva questions, answers and a suggested demonstration flow.
- `outputs/summary/`: aggregate metrics, split counts, cleaning log and confusion matrices. No raw review text is included.
- `requirements.txt`: pinned Python dependencies.
- Windows launch/setup batch files.

## Dataset and model artifacts are not included

The raw and cleaned review datasets and serialized Joblib models are deliberately excluded from this public repository. The dataset publisher lists an MIT licence, but the underlying review redistribution rights have not been independently verified. Obtain the dataset from [MAiDE-up on Hugging Face](https://huggingface.co/datasets/MichiganNLP/MAiDE-up) and check the applicable terms before use or redistribution.

## Reproduce the pipeline

Use 64-bit Python 3.12 on Windows (or a compatible Python environment on another OS).

1. Obtain the MAiDE-up source CSV and save it locally.
2. Create these folders if they do not already exist: `data/raw`, `data/cleaned`, `models`, `outputs`.
3. Create and activate a virtual environment, then install dependencies:

   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate

   pip install -r requirements.txt
   ```

4. Run the scripts from this folder in order:

   ```bash
   python scripts/02_clean.py PATH_TO_ALL_DATA.csv
   python scripts/03_eda.py
   python scripts/04_tfidf_similarity.py
   python scripts/05_models.py
   ```

5. Launch the desktop app:

   ```bash
   python -m app.main
   ```

The dashboard requires the generated local CSV files and model artifacts. The GUI and offline operation should be tested on the target machine before being described as verified.

## Dataset and evaluation snapshot

- 1,993 cleaned reviews: 997 French and 996 German.
- Rating-derived labels: below 5 = Negative; 5 to below 7 = Neutral; 7 and above = Positive.
- TF-IDF uses unigrams and bigrams and is fitted on training data only.
- Four models are compared: Multinomial Naive Bayes, Logistic Regression, Linear SVM and Random Forest.
- Linear SVM is selected by validation macro F1 (60.81%).
- Selected SVM held-out test accuracy: 65.22%; test macro F1: 51.50%.
- Naive Bayes achieved the highest test macro F1 (60.88%), but the model choice remains based on validation performance to preserve the test set as an independent evaluation.
- Selected SVM neutral recall: 8.70%.

## Limitations

The 6,000-review target was not reached. Rating-based labels are proxies rather than human-annotated textual sentiment. Language detection is heuristic, neutral-class recall is weak, and near-duplicate/language-content audits remain incomplete. See `DATA_SOURCES.md` and `outputs/summary/`.
