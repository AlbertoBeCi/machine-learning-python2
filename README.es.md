![California Housing Clustering](assets/banner.jpg)

# Sistema de Agrupación de Casas (California Housing)

Proyecto de Machine Learning híbrido (aprendizaje no supervisado + supervisado) sobre el conjunto de datos **California Housing**, utilizando las variables `Latitude`, `Longitude` y `MedInc`:

1. **Clustering no supervisado (`K-Means`, $k=6$)**: agrupa las viviendas en 6 regiones socio-geográficas.
2. **Clasificación supervisada (`RandomForestClassifier`)**: aprende a predecir el cluster asignado por K-Means sobre datos nuevos con un **99.56% de accuracy** en test.

---

## Estructura del Proyecto

- **`assets/banner.jpg`** → Banner del proyecto para GitHub.
- **`data/raw/housing.csv`** → Conjunto de datos California Housing.
- **`src/explore.ipynb`** → Notebook interactivo con el análisis exploratorio, gráficas de clusters (`train` y `test`), comparación de 4 clasificadores y matriz de confusión.
- **`src/app.py`** → Script reproducible que entrena ambos modelos y los guarda en `models/`.
- **`models/`** → Modelos serializados con `joblib`:
  - `kmeans_6_clusters.joblib`
  - `supervised_classifier.joblib`
- **`requirements.txt`** → Dependencias de Python del proyecto.

---

## Cómo Levantar y Probar el Proyecto

### 1. Clonar e instalar dependencias

```bash
git clone <URL_DEL_REPOSITORIO>
cd machine-learning-python2
pip install -r requirements.txt
```

> Si quieres ejecutar el notebook desde terminal, asegúrate de tener `nbconvert` e `ipykernel`:
> ```bash
> pip install nbconvert ipykernel joblib scikit-learn matplotlib seaborn pandas numpy requests
> ```

### 2. Ejecutar el pipeline principal (`app.py`)

Entrena el modelo `K-Means` (6 clusters), evalúa el clasificador supervisado (`RandomForestClassifier`) y guarda ambos modelos en `models/`:

```bash
python src/app.py
```

### 3. Ejecutar el notebook completo (`explore.ipynb`)

Para re-ejecutar todas las celdas y actualizar las gráficas incrustadas:

```bash
python -m jupyter nbconvert --to notebook --execute --inplace src/explore.ipynb
```

O ábrelo directamente en VS Code / Jupyter Lab:

```bash
jupyter lab src/explore.ipynb
```

### 4. Probar los modelos guardados (Inferencia)

Verifica que `kmeans_6_clusters.joblib` y `supervised_classifier.joblib` se cargan correctamente y predicen sobre un punto de ejemplo:

```bash
python -c "import joblib, pandas as pd; km = joblib.load('models/kmeans_6_clusters.joblib'); clf = joblib.load('models/supervised_classifier.joblib'); sample = pd.DataFrame([[37.88, -122.23, 8.3252]], columns=['Latitude','Longitude','MedInc']); print('KMeans:', km.predict(sample), 'Supervised:', clf.predict(sample))"
```
