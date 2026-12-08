# Sentiment and Emotion Analysis Using AI

An NLP and machine-learning project that analyzes a text input from two perspectives:

1. **Sentiment analysis** – identifies the overall polarity of the text, such as positive or negative (and neutral only if that class is present in the trained dataset).
2. **Emotion analysis** – predicts the emotion expressed in the text using the emotion classes available in the emotion dataset.

The project uses separately trained machine-learning models and stores their preprocessing/model objects as `.pkl` files in one folder for reuse during prediction.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Datasets](#datasets)
- [Model Implementation](#model-implementation)
- [Saved Model Files](#saved-model-files)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [How to Run](#how-to-run)
- [Prediction Workflow](#prediction-workflow)
- [Important Notes](#important-notes)

## Project Overview

The goal of this project is to build an AI-based text analysis system that can understand both the **sentiment** and the **emotion** expressed in a sentence.

For example, a sentence may have a negative sentiment and express an emotion such as sadness, anger, or fear. Sentiment and emotion are related, but they are different classification tasks. Therefore, this project uses two independent classification workflows:

- A sentiment classifier trained using the sentiment CSV dataset.
- An emotion classifier trained using the emotion CSV dataset.

Each model is trained independently so that it can learn the label categories and vocabulary patterns of its own dataset.

## Datasets

The project uses two CSV datasets.

### 1. Sentiment Dataset

The sentiment dataset contains text samples and their corresponding sentiment labels.

In the sentiment dataset used during development:

| Column | Description |
|---|---|
| `sentence` | The input text or sentence |
| `sentiment` | The sentiment label, such as `positive` or `negative` |

The development notebook records **3,309 rows** and no missing values in this dataset. The training workflow keeps the `sentence` and `sentiment` columns, removes incomplete rows, and normalizes the label text.

The dataset is used to train a model that classifies text according to its sentiment. If you replace the CSV with another dataset, check its column names and labels before running the training code.

### 2. Emotion Dataset

The emotion dataset contains text samples paired with emotion labels. It is used to train the emotion classification model.

The exact column names, number of records, and emotion categories depend on the emotion CSV file included in your project. Check the CSV before training and make sure the code selects the correct text column and emotion-label column.

Examples of emotion categories may include joy, sadness, anger, fear, love, or surprise; **the model can predict only the categories that were present in its training data**.

### Dataset Preparation

Typical preparation steps for both datasets include:

- Load the CSV file using Pandas.
- Inspect the dataset shape, columns, data types, missing values, and duplicate records.
- Select the text and target-label columns.
- Remove or handle missing values.
- Normalize label text where appropriate.
- Clean the text before converting it into numerical features.

## Model Implementation

The project uses Natural Language Processing (NLP) techniques and Logistic Regression for text classification.

### 1. Text Preprocessing

Text preprocessing helps reduce noise and standardize the input. The sentiment development workflow includes:

- Converting text to lowercase.
- Removing non-alphabetic characters.
- Splitting text into tokens.
- Removing English stop words.
- Applying Porter stemming.

The same preprocessing logic used during training must also be applied to new input text during prediction. If the emotion model uses a different preprocessing procedure, retain that model's own procedure.

### 2. TF-IDF Feature Extraction

Machine-learning algorithms require numerical input. TF-IDF (Term Frequency–Inverse Document Frequency) converts text into numerical feature vectors based on the importance of words in the dataset.

The sentiment development notebook uses:

```python
TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
```

- `max_features=5000` limits the vocabulary to at most 5,000 features.
- `ngram_range=(1, 2)` considers both individual words (unigrams) and two-word combinations (bigrams).

The TF-IDF vectorizer is fitted on training text only. Validation and future input text are transformed using that already-fitted vectorizer. Do not fit a new vectorizer on prediction input.

If the emotion model was trained with TF-IDF, its fitted vectorizer must be saved and loaded separately from the sentiment vectorizer.

### 3. Logistic Regression – Sentiment Classification

Logistic Regression is used as the sentiment classification algorithm. It learns relationships between TF-IDF text features and sentiment labels.

The sentiment workflow described in the development notebook uses a stratified train/validation split with:

- Validation proportion: 25%
- Random state: 42
- Stratification: based on the sentiment labels

The notebook also compares Logistic Regression with other classifiers during experimentation. The final deployed sentiment model should be the model object that you selected and saved after evaluation.

### 4. Logistic Regression – Emotion Classification

A separate Logistic Regression classifier is trained on the emotion dataset. It learns to map the numerical text features to the emotion labels in that dataset.

This is a multi-class classification task when the dataset contains more than two emotion categories. The model's possible outputs are limited to the emotion labels used during training.

Keep the emotion model's fitted preprocessing/vectorizer and any label encoder together with the classifier so that predictions are decoded correctly.

### 5. Model Evaluation

Evaluate each model on data that was held out from training. Useful metrics include:

- **Accuracy:** proportion of predictions that are correct.
- **Precision:** how often predictions for a class are correct.
- **Recall:** how many actual examples of a class are found.
- **F1-score:** harmonic mean of precision and recall.
- **Confusion matrix:** shows correct and incorrect predictions by class.

Do not add an accuracy value to this README unless it comes from the final model's actual evaluation output. Validation performance is an estimate and may differ on new real-world text.

## Saved Model Files

After training, the required model artifacts are saved as pickle (`.pkl`) files and collected in one folder.

A typical set of artifacts is:

| Example file name | Purpose |
|---|---|
| `sentiment_tfidf.pkl` | Fitted TF-IDF vectorizer for sentiment |
| `sentiment_model.pkl` | Trained sentiment Logistic Regression model |
| `sentiment_label_encoder.pkl` | Label encoder for sentiment, if one was used |
| `emotion_tfidf.pkl` | Fitted TF-IDF vectorizer for emotion, if used |
| `emotion_model.pkl` | Trained emotion Logistic Regression model |
| `emotion_label_encoder.pkl` | Label encoder for emotion, if one was used |

**Important:** These are illustrative filenames. Replace them with the exact filenames in your model folder. If your saved files contain complete scikit-learn Pipelines, a separate vectorizer or encoder file may not be needed.

The sentiment and emotion artifacts must not be mixed up. Each classifier must be used with the exact preprocessing and feature-extraction objects with which it was trained.

## Project Structure

One possible organization for the project is:

```text
sentiment-and-emotion-analysis/
│
├── datasets/
│   ├── sentiment.csv
│   └── emotion.csv
│
├── notebooks/
│   ├── sentiment_analysis.ipynb
│   └── emotion_analysis.ipynb
│
├── models/
│   ├── sentiment_tfidf.pkl
│   ├── sentiment_model.pkl
│   ├── sentiment_label_encoder.pkl
│   ├── emotion_tfidf.pkl
│   ├── emotion_model.pkl
│   └── emotion_label_encoder.pkl
│
├── app.py                 # Optional application or prediction interface
├── requirements.txt
└── README.md
```

Your actual folder and file names may be different. Update this tree to match the files committed with your project.

## Requirements

The training and inference environment may use the following Python libraries, depending on the scripts in the repository:

```bash
pip install pandas numpy scikit-learn nltk matplotlib seaborn wordcloud joblib
```

Python's built-in `pickle` module can also be used to load and save `.pkl` files. If your project uses `joblib` for serialization, keep using `joblib` consistently.

## How to Run

1. Clone or download the project repository.
2. Create and activate a Python virtual environment (recommended).
3. Install the required packages.
4. Place the two CSV datasets in the dataset folder, or update the dataset paths in your training notebooks/scripts.
5. Run the sentiment and emotion training workflows if you want to retrain the models.
6. Confirm that the saved `.pkl` files are present in the model folder.
7. Run your prediction script or application, if included.

Example virtual environment commands:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

## Prediction Workflow

For a new text input, the intended workflow is:

1. Accept a sentence from the user.
2. Apply the same text-cleaning steps used during training.
3. Transform the cleaned text using the corresponding saved TF-IDF vectorizer (if the model uses TF-IDF).
4. Pass the feature vector to the corresponding trained classifier.
5. Convert the predicted class back to its original label using the saved label encoder, if applicable.
6. Display the sentiment and emotion predictions.

Conceptually, the application produces two separate outputs:

```text
Input text: "I am really happy with the result!"

Sentiment prediction: positive
Emotion prediction: <predicted emotion class>
```

The emotion shown above is illustrative; the actual output depends on the trained model and its dataset.

## Important Notes

- The sentiment and emotion models are independent classifiers; one predicts sentiment and the other predicts emotion.
- The saved vectorizer, classifier, preprocessing logic, and label encoder must match the training setup.
- Pickle files should be loaded only from trusted sources. Loading an untrusted `.pkl` file can execute malicious code.
- Scikit-learn model files may not be compatible across different library versions. Ideally, record the Python and scikit-learn versions used to train the models.
- Model predictions are estimates based on learned dataset patterns. They may not correctly interpret sarcasm, slang, context, mixed emotions, or ambiguous sentences.
- Review the dataset's license and usage conditions before redistributing it.

---

## Future Improvements

- Add a user-friendly web interface.
- Display prediction confidence scores where supported.
- Evaluate performance on a separate, unseen test dataset.
- Improve handling of slang, spelling variations, sarcasm, and context.
- Experiment with advanced NLP models such as transformer-based classifiers.

---

**Project Title:** Sentiment and Emotion Analysis Using AI  
**Techniques:** Natural Language Processing (NLP), TF-IDF, Logistic Regression  
**Model Storage:** Pickle (`.pkl`) files
