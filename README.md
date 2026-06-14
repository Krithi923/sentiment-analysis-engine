# Supervised Sentiment Analysis Bot 🤖

A robust, interactive Natural Language Processing (NLP) pipeline built with Python and Scikit-Learn to classify text reviews into positive or negative sentiments. This project scales up from a basic dictionary prototype to a 1,000-sample dataset with built-in interactive inference capabilities.

## 🚀 Features

- **Scalable Data Loading:** Replaced manual dictionaries with optimized `pandas` CSV data ingestion.
- **Advanced Vectorization:** Implements word-pairing features via `CountVectorizer(ngram_range=(1, 2))` to capture local linguistic context better than single-word models.
- **Fast Multiclass Inference:** Built on a `MultinomialNB` (Naive Bayes) classification head, achieving high evaluation accuracy on structured inputs.
- **Interactive CLI Agent:** Equipped with a live `while` loop interface for real-time string classification and prediction testing.
- **Automated Error Logging:** Includes debugging scripts designed to filter out and display misclassified samples for precise model debugging.

---

## 📊 Dataset Specifications

The model is trained on a balanced tracking dataset containing 1,000 unique customer product reviews:
- **Positive Samples (1):** 500 structured high-praise instances.
- **Negative Samples (0):** 500 structured critical-praise/complaint instances.
- **Data Partitioning:** Split dynamically using an 85/15 train-test validation schema via `train_test_split(test_size=0.15)`.

---

## 🛠️ Installation & Quick Start

### 1. Prerequisites
Ensure you have Python installed, then install the required machine learning dependencies:
```bash
pip install pandas scikit-learn 
```

---

## 🔬 Model Validation & Case Studies

During the development and adversarial testing phases of this engine, two critical natural language edge cases were successfully uncovered and documented:

### 1. The Sarcasm Vulnerability Trap

* **Test Case:** `"I love wasting my time in the morning traffic"`
* **AI Classification:** `POSITIVE 👍`
* **Analysis:** Because the architecture utilizes a "Bag of Words" frequency math approach, the high probability weight of the word `"love"` overrode the negative structural terms (`"wasting"`, `"traffic"`). This highlights the fundamental limitation of traditional Naive Bayes models compared to deep-learning Contextual Transformers when processing irony or sarcasm.

### 2. Out-of-Vocabulary Bias & Phrasing Sensitivity (The "Draco Malfoy" Paradox)

Adversarial testing using an unmodeled entity (`"Draco Malfoy"`) exposed how sensitive the Naive Bayes probability math is to specific semantic anchors:

* **Test Case A:** `"I love Draco Malfoy"` -> **AI Classification:** `NEGATIVE 👎` (Incorrect)
* **Test Case B:** `"I am big fan of Draco Malfoy"` -> **AI Classification:** `POSITIVE 👍` (Correct)
* **Analysis:** Because the tokens `"Draco"` and `"Malfoy"` are completely out-of-vocabulary (OOV), the model relies entirely on the remaining words. In Test Case A, the token `"love"` did not possess enough isolated positive probability weight to overcome the OOV penalty. However, in Test Case B, the multi-word anchor `"big fan of"` held an overwhelmingly high positive weight in the training set, completely overdriving the OOV threshold and flipping the prediction back to correct.

---
## 🔮 Future Roadmap

- Upgrade the feature extraction backbone from a generic frequency matrix to dense sequence vector embeddings using pre-trained Transformer layers (e.g., Hugging Face `BERT`).
- Introduce a third `neutral` string classification boundary using updated threshold configuration mapping metrics.