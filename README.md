# 📧 Spam Message Classifier (ML Project)

A simple Machine Learning project that classifies messages as Spam or Not Spam using TF-IDF and Logistic Regression.

## 🚀 Features
- Text preprocessing using TF-IDF
- Logistic Regression model
- Naive Bayes comparison
- Simple prediction script
- Clean project structure

## 📂 Project Structure
- `notebook/` → Jupyter notebook (development & Colab)
- `src/` → training & prediction scripts
- `model/` → saved ML model (generated after training)
- `data/` → dataset (mail_data.csv)

## 🧠 Models Used
- TF-IDF Vectorizer
- Logistic Regression
- Naive Bayes

## ▶️ How to Run Locally

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model (run from project root)
```bash
python src/train.py
```

### 3. Run predictions
```bash
python src/predict.py
```

## ☁️ Google Colab
Open `notebook/Spam_Classifier.ipynb` in Colab. The first cell will automatically upload `mail_data.csv` from your computer.
