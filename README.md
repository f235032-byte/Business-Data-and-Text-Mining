# Multilingual Sentiment Analysis and Analytical Dashboard

A Python-based Text Mining project that analyses French and German hotel reviews and classifies rating-derived sentiment into **Negative**, **Neutral**, and **Positive** categories. The project includes a reproducible preprocessing and model-training pipeline, four machine-learning baselines, and a five-tab PyQt5 desktop dashboard.

## Project overview

- **Dataset:** MAiDE-up (MichiganNLP), selected French and German human-written hotel reviews
- **Final cleaned sample:** 1,993 reviews (997 French, 996 German)
- **Text representation:** TF-IDF with unigrams and bigrams
- **Models compared:** Multinomial Naive Bayes, Logistic Regression, Linear SVM, Random Forest
- **Dashboard:** PyQt5 with Dataset Summary, Text Analytics, Sentiment Analytics, Model Evaluation, and Result Interpretation tabs

## Evaluation snapshot

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Multinomial Naive Bayes | 58.10% | 66.56% | 60.88% |
| Logistic Regression | 57.94% | 62.88% | 55.15% |
| Linear SVM | **60.81%** | 65.22% | 51.50% |
| Random Forest | 46.33% | 60.20% | 43.93% |

**Linear SVM was selected using validation macro F1.** The held-out test set was reserved for final evaluation and was not used to change the selected model. Naive Bayes happened to score higher on this test set; model selection remains based on the validation set.

The selected SVM's neutral-class recall was **8.70%**, indicating a substantial weakness that should be addressed in future work.

## Repository contents

- `text-mining/app/` — PyQt5 dashboard and inference/analytics backend
- `text-mining/scripts/` — cleaning, EDA, TF-IDF/similarity, and model-training scripts
- `text-mining/docs/` — data-source notes and viva/demo guide
- `text-mining/outputs/summary/` — aggregate evaluation results and confusion matrices

## Run and reproduce

The repository intentionally does **not** include the raw/cleaned review datasets or serialized Joblib models. The dataset publisher lists an MIT licence, but the underlying review rights have not been independently verified. Please obtain the dataset from the source and review its applicable terms before using or redistributing it.

Dataset source: [MAiDE-up on Hugging Face](https://huggingface.co/datasets/MichiganNLP/MAiDE-up)

The full local application requires the generated data files and trained model artifacts. See [text-mining/README.md](text-mining/README.md) for setup and reproduction instructions.

## Important limitations

- The project contains 1,993 cleaned reviews; the original target of 6,000 was not reached.
- Sentiment labels are derived from numerical ratings and are proxies, not human-annotated textual sentiment.
- Neutral-class recall is weak for the validation-selected SVM.
- Automatic language detection is heuristic.
- Near-duplicate and language-content audits remain incomplete.
- GUI launch and full offline operation should be verified on the target Windows machine before presenting them as tested.

## Academic context

Developed as a BSBA Text Mining course project at FAST National University of Computer and Emerging Sciences.

