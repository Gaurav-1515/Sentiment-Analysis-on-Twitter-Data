# 📝 Sentiment-Analysis-on-Twitter-Data

## 📌 Overview

This project performs **Sentiment Analysis** on tweets from a dataset using **Natural Language Processing (NLP)**.
The tweets are classified into **Positive**, **Negative**, or **Neutral** categories.

It uses:

* ✅ `NLTK` for preprocessing & sentiment analysis
* ✅ `VADER` sentiment analyzer for auto-labeling
* ✅ `Scikit-learn` for feature extraction & ML model
* ✅ `TF-IDF` for converting text into numerical features

## ⚙️ Features

* Preprocess tweets (remove links, mentions, punctuation, stopwords)
* Auto-generate sentiment labels using **VADER**
* Train a **Logistic Regression model** on TF-IDF features
* Evaluate model performance using **classification metrics**
* Predict sentiment for **new unseen tweets**

## 🛠️ Tech Stack

* **Python** 🐍
* **Libraries:**

  * `pandas` → dataset handling
  * `nltk` → tokenization, stopwords, VADER sentiment
  * `scikit-learn` → TF-IDF, ML model, evaluation
  * `matplotlib` / `seaborn` → (optional) visualization

## 📂 Dataset Structure

The dataset contains the following columns:

| Tweet\_ID | Username | Text        | Retweets | Likes | Timestamp |
| --------- | -------- | ----------- | -------- | ----- | --------- |
| 1         | julie81  | Party       | 2        | 25    | ...       |
| 2         | richardh | Hotel still | 35       | 29    | ...       |

## 📂 Project Structure

```
📦 twitter-sentiment-analysis
 ┣ 📜 dataset.csv          # Input dataset
 ┣ 📜 task1.py             # Main Python script
 ┣ 📜 requirements.txt     # Dependencies
 ┗ 📜 README.md            # Documentation
```

## 🚀 Installation & Usage

### 1️⃣ Clone Repository

```bash
git clone https://github.com/your-username/twitter-sentiment-analysis.git
cd twitter-sentiment-analysis
```

### 2️⃣ Create Virtual Environment (Optional but Recommended)

```bash
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # Linux/Mac
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

### 4️⃣ Run Script

```bash
python task1.py
```

---

## 📊 Example Workflow

### 🔹 Preprocessing Example

**Input:** `"@user This is an AMAZING movie! 😍 https://movie.com"`
**Output:** `"amazing movie"`

---

### 🔹 Sentiment Prediction Example

```python
sample_tweets = ["I love this phone!", 
                 "This hotel is terrible", 
                 "Going to office tomorrow"]

# Output:
"I love this phone!" -> Positive  
"This hotel is terrible" -> Negative  
"Going to office tomorrow" -> Neutral  
```

---

## 📈 Model Evaluation

The model performance is measured using:

* **Accuracy**
* **Precision**
* **Recall**
* **F1-score**

Example output (classification report):

```
              precision    recall  f1-score   support
   Negative       0.82      0.79      0.80        50
   Neutral        0.74      0.70      0.72        40
   Positive       0.87      0.90      0.88        60
```

---

## 📌 Future Enhancements

* Train Deep Learning models (LSTM, BERT)
* Deploy with **Flask/Streamlit** for real-time predictions
* Add visualization dashboard for sentiment trends

# OUTPUT
<img width="1919" height="1140" alt="Image" src="https://github.com/user-attachments/assets/c35382b8-59a8-4827-81c1-2edfb59f9076" />
