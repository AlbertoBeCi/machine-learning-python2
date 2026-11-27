import os
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


DATA_PATH = os.path.join("data", "raw", "housing.csv")
DATA_URL = "https://breathecode.herokuapp.com/asset/internal-link?id=809&path=housing.csv"
MODELS_DIR = "models"
FEATURES = ["Latitude", "Longitude", "MedInc"]
RANDOM_STATE = 42


def load_data() -> pd.DataFrame:
    """Load California Housing dataset from local path or fallback URL."""
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        df = pd.read_csv(DATA_URL)
        os.makedirs(os.path.dirname(DATA_PATH), exist_ok=True)
        df.to_csv(DATA_PATH, index=False)
    return df[FEATURES].copy()


def main() -> None:
    df = load_data()
    X_train, X_test = train_test_split(df, test_size=0.2, random_state=RANDOM_STATE)

    # Paso 2 y 3: Entrenar K-Means (6 clusters) y predecir en test
    kmeans = KMeans(n_clusters=6, random_state=RANDOM_STATE, n_init="auto")
    y_train = pd.Categorical(kmeans.fit_predict(X_train))
    y_test = pd.Categorical(kmeans.predict(X_test), categories=y_train.categories)

    print("Distribución de clusters en train:")
    print(pd.Series(y_train).value_counts().sort_index())

    # Paso 4: Entrenar modelo de clasificación supervisada
    clf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    clf.fit(X_train, y_train.astype(int))
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test.astype(int), y_pred)
    print(f"\nAccuracy RandomForestClassifier en test: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test.astype(int), y_pred))

    # Paso 5: Guardar ambos modelos
    os.makedirs(MODELS_DIR, exist_ok=True)
    kmeans_path = os.path.join(MODELS_DIR, "kmeans_6_clusters.joblib")
    clf_path = os.path.join(MODELS_DIR, "supervised_classifier.joblib")
    joblib.dump(kmeans, kmeans_path)
    joblib.dump(clf, clf_path)
    print(f"Modelos guardados en: {kmeans_path} y {clf_path}")


if __name__ == "__main__":
    main()
