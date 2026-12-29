<p align="center"><img src="assets/banner.svg" alt="Machine Learning Projects by Kapil Choudhary" width="100%"></p>

<p align="center">
<img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white">
<img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white">
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white">
<img src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white">
</p>

Five beginner-friendly projects, each solving a different kind of machine learning problem.

## 🚀 Projects

| Project | What it does | Method |
|---|---|---|
| 🩺 [Diabetes Risk](1-diabetes) | Diabetes risk score | Random Forest |
| 🎓 [Student Score](2-student-score) | Predicts math marks | Ridge regression |
| 📩 [Spam Detector](3-spam-detector) | Flags spam messages | TF-IDF + Linear SVM |
| 🎬 [Movie Recommender](4-movie-recommender) | Finds similar movies | Cosine similarity |
| 😴 [Drowsiness Alert](5-drowsiness-alert) | Webcam eye-closure alert | OpenCV Haar cascades |

## 📊 Results

<img src="assets/results.svg" alt="Test set results" width="100%">

## 🔄 Workflow

```mermaid
flowchart LR
    A[Dataset] --> B[Cleaning] --> C[Train / test split] --> D[Model] --> E[Evaluation] --> F[Streamlit app]
```

The recommender and drowsiness projects work differently: they use similarity scoring and pre-trained detectors.

## ⚙️ Run

```bash
git clone https://github.com/iamkapilchoudhary/ml-projects.git
cd ml-projects
pip install -r requirements.txt
cd 1-diabetes && streamlit run app.py      # same for 2, 3, 4
# project 5: cd 5-drowsiness-alert && python main.py
```

Datasets download automatically on first run (internet needed).

## 📚 Data sources and inspiration
- Diabetes: https://github.com/shsarv/Machine-Learning-Projects
- Student: https://github.com/KalyanMurapaka45/Student-Perfomance-Prediction
- Spam: https://github.com/KalyanMurapaka45/Spam-Email-Detection
- Movies: https://github.com/KalyanMurapaka45/End-to-End-Movie-Recommendation-System
- Drowsiness idea: https://github.com/shsarv/Machine-Learning-Projects
