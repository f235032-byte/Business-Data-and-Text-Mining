# Viva and demonstration guide

FAST National University of Computer and Emerging Sciences | Text Mining | Group 01 | BSBA

## Opening (English)

Our project uses French and German hotel reviews from the MAiDE-up dataset to classify rating-derived sentiment into three classes. We compare four classifiers using a joint TF-IDF representation, select a model using validation macro F1, and develop a local desktop dashboard for review exploration, sentiment prediction, and model evaluation.

## Viva questions and short answers

1. **What is text mining?** Extracting useful patterns and information from unstructured text.
2. **What is the dataset source?** MAiDE-up on Hugging Face (MichiganNLP); the selected subset uses source 0 human-written reviews and excludes source 1.
3. **How many reviews are there?** 2,000 selected initially; 1,993 after cleaning (997 French and 996 German). The 6,000-review target was not reached.
4. **How are sentiment labels assigned?** Rating below 5 = Negative; 5 to below 7 = Neutral; 7 and above = Positive. These are rating proxies, not human annotations of textual sentiment.
5. **What preprocessing was performed?** Unicode NFC normalization, lowercasing, HTML/URL/punctuation/emoji removal, tokenization, language-specific stopword removal, exact duplicate removal, and removal of reviews shorter than three normalized words.
6. **Why preserve negation?** French *pas* and German *nicht* can reverse meaning. Removing them can change sentiment.
7. **What is TF-IDF?** Term Frequency–Inverse Document Frequency; it converts text into numerical features and gives more weight to informative terms. The project uses unigrams and bigrams.
8. **How was the data split?** Stratified 70:15:15 split: 1,395 training, 299 validation, 299 test; random seed 42.
9. **What is cosine similarity?** A measure of lexical overlap between vectors; it does not prove translation or semantic equivalence.
10. **What is Multinomial Naive Bayes?** A probabilistic classifier based on feature likelihoods, using a conditional-independence approximation.
11. **What is Logistic Regression?** A supervised linear classification model that estimates class probabilities.
12. **What is Linear SVM?** A classifier that learns separating margins in a feature space. The selected C value was 0.25; sigmoid calibration was used for probability estimates.
13. **What is Random Forest?** An ensemble of decision trees; 200 trees were selected.
14. **What is class imbalance?** Unequal class counts. The sample contains 993 Positive, 542 Negative, and 458 Neutral reviews. Balanced weighting was used.
15. **Accuracy vs macro F1?** Accuracy is the fraction correct. Macro F1 averages class-wise F1 scores equally, so each class has equal influence.
16. **Which model was selected?** Linear SVM, based on validation macro F1 of 60.81%. Its test accuracy was 65.22% and test macro F1 was 51.50%.
17. **Why not choose Naive Bayes?** Naive Bayes had the highest test accuracy (66.56%) and test macro F1 (60.88%), but the final model was selected using validation results. The test set was reserved for final evaluation.
18. **What is a confusion matrix?** A table comparing actual and predicted classes. Rows are actual labels and columns are predicted labels.
19. **What was the selected model's main weakness?** Neutral recall was 8.70% (6 of 69 neutral test examples).
20. **What does confidence mean?** It is an estimated calibrated probability, not a guarantee.
21. **Can the app work offline?** The app is designed to use local CSVs and saved models after dependency installation. Verify offline operation on the target machine before claiming it is tested.
22. **What are the limitations?** The target sample size was not reached, labels are rating proxies, neutral recall is weak, language detection is heuristic, near-duplicate/content audits remain pending, and underlying review rights require verification.

## Suggested dashboard demonstration

1. **Dataset Summary:** Show the 1,993 cleaned reviews and language/sentiment counts.
2. **Text Analytics:** Show word frequencies, TF-IDF terms, review lengths, and cosine similarity.
3. **Sentiment Analytics:** Enter a French or German example and demonstrate a sentiment prediction.
4. **Model Evaluation:** Compare all four models and explain the validation-based selection.
5. **Result Interpretation:** Discuss neutral-class errors and project limitations.

Example demonstration inputs (not test-set evidence):

- French: \`La chambre était très propre et le personnel très gentil.\`
- German: \`Das Zimmer war nicht sauber und das Personal unfreundlich.\`

The GUI launch and complete offline workflow should be verified on the presentation computer before the viva.
