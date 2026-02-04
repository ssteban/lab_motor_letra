# Motor-Letra: Detección de Potencial Disgrafía

Este proyecto utiliza un conjunto de datos de escritura a mano de niños en edad escolar para entrenar un modelo de machine learning (posiblemente un `Random Forest` dado el nombre de la carpeta `forest`) capaz de identificar indicadores de una potencial disgrafía.

## Conjunto de Datos (Dataset)

El modelo se entrena con el conjunto de datos "Potential Dysgraphia Handwriting Dataset of School-Age Children", que se puede encontrar en Mendeley Data.

- **Enlace de descarga:** [https://data.mendeley.com/datasets/39hr8dx76p/1](https://data.mendeley.com/datasets/39hr8dx76p/1)

### Citación del Dataset

Si utilizas este conjunto de datos en tu investigación, por favor, cita el trabajo original de la siguiente manera:

> Ramlan, Siti Azura (2023), “Potential Dysgraphia Handwriting Dataset of School-Age Children”, Mendeley Data, V1, doi: 10.17632/39hr8dx76p.1

---

## Estructura del Proyecto

El proyecto está organizado en varias carpetas y scripts, cada uno con un propósito específico.

```
C:\Users\ssteb\Documents\proyects\motor-letra\
├─── .gitignore             # Archivo para ignorar ficheros y carpetas en Git.
├─── build_dataset.py       # Script para construir el dataset procesado.
├─── extract_features.py    # Script para extraer características del dataset.
├─── process_folder.py      # Script para procesar los datos iniciales.
├─── save_dataset.py        # Script para guardar el dataset en un formato útil.
├─── README.md              # Este archivo.
│
├─── forest/                # Módulo para el modelo de clasificación.
│    ├─── __init__.py
│    ├─── train.py           # Script para entrenar el modelo.
│    └─── test.py            # Script para evaluar el modelo.
│
└─── (Carpetas ignoradas por Git)
```

### Carpetas y su propósito

A continuación se describen las carpetas principales, incluyendo aquellas que están en el `.gitignore` ya que son necesarias para la ejecución del proyecto:

- **`data/`**: **(Recomendado sacar del `.gitignore` si se quiere compartir una muestra)**. Aquí es donde debes descomprimir y colocar los datos crudos descargados del enlace de Mendeley. Git la ignora para no subir GB de datos al repositorio.
- **`test_data/`**: **(Mantener en `.gitignore`)**. Similar a `data/`, pero destinada a contener datos exclusivos para la fase de pruebas.
- **`output/`**: **(Mantener en `.gitignore`)**. Carpeta donde se guardan los archivos generados durante el proceso, como los datasets procesados, ficheros de características (`features`), o resultados de las predicciones.
- **`modelo/`**: **(Mantener en `.gitignore`)**. En esta carpeta se almacena el modelo ya entrenado y guardado (por ejemplo, un archivo `.pkl` o `.joblib`), para poder cargarlo después sin necesidad de reentrenar.
- **`.venv/`**: **(Mantener en `.gitignore`)**. Carpeta estándar que contiene el entorno virtual de Python con las dependencias del proyecto.
- **`__pycache__/`**: **(Mantener en `.gitignore`)**. Carpeta generada automáticamente por Python que contiene el bytecode compilado.

**Recomendación:** Las carpetas `data`, `test_data`, `output`, `modelo` y `.venv` están correctamente incluidas en el `.gitignore`. Son específicas de tu entorno local y no deben formar parte del repositorio. Este README ya explica cómo y dónde deben crearse.

---

## Flujo de Operación (Paso a Paso)

Para replicar el proyecto desde cero, sigue estos pasos en orden:

### 1. Instalación y Configuración

1.  **Clona el repositorio:**
    ```bash
    git clone <URL-DEL-REPOSITORIO>
    cd motor-letra
    ```

2.  **Crea y activa un entorno virtual:**
    ```bash
    python -m venv .venv
    # En Windows
    .\.venv\Scripts\activate
    # En macOS/Linux
    source .venv/bin/activate
    ```

3.  **Instala las dependencias:**
    Asegúrate de tener un archivo `requirements.txt` o instala manualmente las librerías necesarias (ej. `pandas`, `scikit-learn`, `numpy`, etc.).
    ```bash
    pip install -r requirements.txt
    ```

4.  **Descarga y prepara los datos:**
    - Descarga el dataset desde el [enlace de Mendeley](https://data.mendeley.com/datasets/39hr8dx76p/1).
    - Crea una carpeta llamada `data` en la raíz del proyecto.
    - Descomprime el contenido del dataset dentro de la carpeta `data/`.

### 2. Procesamiento y Entrenamiento

Los scripts deben ejecutarse en la siguiente secuencia para procesar los datos, entrenar el modelo y evaluarlo.

1.  **Procesar la carpeta de datos (`process_folder.py`):**
    Este script probablemente realiza una limpieza inicial o una organización de los archivos descargados.
    ```bash
    python process_folder.py
    ```

2.  **Construir el dataset (`build_dataset.py`):**
    Une los datos procesados en un único conjunto de datos estructurado.
    ```bash
    python build_dataset.py
    ```

3.  **Extraer características (`extract_features.py`):**
    Calcula y extrae las características relevantes de la escritura (presión, inclinación, etc.) y las guarda, probablemente en la carpeta `output/`.
    ```bash
    python extract_features.py
    ```

4.  **Entrenar el modelo (`forest/train.py`):**
    Utiliza las características extraídas para entrenar el modelo de clasificación. El modelo entrenado se guardará en la carpeta `modelo/`.
    ```bash
    python forest/train.py
    ```

### 3. Evaluación

Una vez que el modelo está entrenado y guardado, puedes evaluar su rendimiento.

1.  **Probar el modelo (`forest/test.py`):**
    Este script carga el modelo guardado desde la carpeta `modelo/` y lo utiliza para hacer predicciones sobre un conjunto de datos de prueba, mostrando finalmente las métricas de evaluación (accuracy, F1-score, etc.).
    ```bash
    python forest/test.py
    ```
