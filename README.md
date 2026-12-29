<p align="center"><img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=30&duration=3000&pause=800&color=00C9FF&center=true&vCenter=true&width=700&lines=Machine+Learning+Projects;Data+Science+%26+AI;Computer+Vision;NLP+%26+Recommendation" alt="Machine Learning, Data Science and AI"></p>

<p align="center"><img src="assets/banner.svg" alt="Machine Learning Projects by Kapil Choudhary" width="100%"></p>

<p align="center">
<img src="https://img.shields.io/github/stars/iamkapilchoudhary/ml-projects?logo=github">
<img src="https://img.shields.io/github/forks/iamkapilchoudhary/ml-projects?logo=git&logoColor=white">
<img src="https://img.shields.io/github/last-commit/iamkapilchoudhary/ml-projects">
<br>
<img src="https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white">
<img src="https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white">
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white">
<img src="https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white">
</p>

## 🌍 Real-life problems, simple solutions

| Problem | My project |
|---|---|
| 🩺 Health risk often goes unnoticed until late | [Diabetes Risk](1-diabetes): a risk score from health readings |
| 🎓 Students who need help are spotted too late | [Student Score](2-student-score): estimates math marks |
| 📩 Fake prize messages trap people | [Spam Detector](3-spam-detector): flags suspicious text |
| 🎬 Choosing what to watch takes too long | [Movie Recommender](4-movie-recommender): suggests similar movies |
| 😴 A sleepy driver is a danger on the road | [Drowsiness Alert](5-drowsiness-alert): warns when eyes stay closed |

These are learning prototypes, not tools for medical or road-safety use.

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

<details>
<summary>Dataset credits</summary>

Diabetes: <a href="https://github.com/shsarv/Machine-Learning-Projects">shsarv</a>. Student, spam and movie data: <a href="https://github.com/KalyanMurapaka45">KalyanMurapaka45</a>.
</details>
