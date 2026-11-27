![California Housing Clustering](assets/banner.jpg)

# California Housing Clustering System

Hybrid Machine Learning project (unsupervised + supervised learning) using the **California Housing** dataset (`Latitude`, `Longitude`, and `MedInc`):

1. **Unsupervised Clustering (`K-Means`, $k=6$)**: groups houses into 6 socio-geographic clusters.
2. **Supervised Classification (`RandomForestClassifier`)**: learns to predict the K-Means cluster on unseen data with **99.56% test accuracy**.

---

## Project Structure

- **`assets/banner.jpg`** → GitHub repository banner.
- **`data/raw/housing.csv`** → California Housing dataset.
- **`src/explore.ipynb`** → Exploratory notebook with cluster maps (`train` & `test`), classifier comparison, and confusion matrix.
- **`src/app.py`** → Reproducible script that trains and saves both models into `models/`.
- **`models/`** → Serialized models (`joblib`):
  - `kmeans_6_clusters.joblib`
  - `supervised_classifier.joblib`
- **`requirements.txt`** → Python dependencies.

---

## Setup & Usage

### 1. Install dependencies

```bash
git clone <REPOSITORY_URL>
cd machine-learning-python2
pip install -r requirements.txt
```

> To execute the notebook from the CLI, ensure `nbconvert` and `ipykernel` are installed:
> ```bash
> pip install nbconvert ipykernel joblib scikit-learn matplotlib seaborn pandas numpy requests
> ```

### 2. Run the main pipeline (`app.py`)

Trains `K-Means` (6 clusters), evaluates `RandomForestClassifier`, and saves both models in `models/`:

```bash
python src/app.py
```

### 3. Execute the notebook (`explore.ipynb`)

```bash
python -m jupyter nbconvert --to notebook --execute --inplace src/explore.ipynb
```

Or open it interactively:

```bash
jupyter lab src/explore.ipynb
```

### 4. Test saved models (Inference)

```bash
python -c "import joblib, pandas as pd; km = joblib.load('models/kmeans_6_clusters.joblib'); clf = joblib.load('models/supervised_classifier.joblib'); sample = pd.DataFrame([[37.88, -122.23, 8.3252]], columns=['Latitude','Longitude','MedInc']); print('KMeans:', km.predict(sample), 'Supervised:', clf.predict(sample))"
```
