# Solemne III — Dashboard Interactivo de Intención de Compra en E-commerce (Grupo 11)

Proyecto de Ciencia de Datos desarrollado bajo la metodología **CRISP-DM** utilizando el conjunto de datos **Online Shoppers Purchasing Intention** (UCI Machine Learning Repository, ID `468`, DOI `10.24432/C5F88Q`) y desplegado como dashboard interactivo con **Python, Streamlit y Plotly**.

## Información del Proyecto
- **Asignatura:** Introducción a la Ciencia de Datos (Solemne III — Semana 17)
- **Grupo:** 11 (5 integrantes)
- **Semilla aleatoria fija (`SEED`):** `11`
- **Modelo ganador:** `Random Forest (balanced)` + calibración isotónica ajustada solo sobre `X_train`
- **Desempeño en `X_test` (`n = 2.935`):** `Recall (Compra) = 76,64 %` (meta `≥ 70 %` cumplida), `Precisión = 59,69 %`, `F1 = 0,6711`, `ROC-AUC = 0,9257`, `PR-AUC = 0,7369`
- **URL Pública (Streamlit Community Cloud):** *(Insertar URL pública tras el despliegue)*

---

## Estructura del Repositorio
```text
├── .streamlit/
│   └── config.toml                       # Configuración visual del dashboard
├── app/
│   └── app.py                            # Aplicación web interactiva (Streamlit + Plotly)
├── data/
│   └── online_shoppers_raw.csv           # Respaldo local de referencia
├── models/
│   ├── modelo_ganador_rf.joblib          # Pipeline Random Forest serializado (2,96 MB)
│   ├── calibrador_isotonic.joblib        # Calibrador isotónico ajustado en train (12,31 MB)
│   ├── resultados_evaluacion.json        # Métricas oficiales, calibración y subgrupos
│   └── test_set_dashboard.csv            # Conjunto de prueba con predicciones y scores
├── notebooks/
│   └── Cuaderno_1_Proyecto_Grupo11.ipynb # Cuaderno maestro ejecutado (celdas 1 a 21, SEED=11)
├── report/                               # Avances estructurados por etapa y gráficos PNG
├── src/
│   ├── config.py                         # Constantes globales (SEED = 11, DATASET_ID = 468)
│   ├── features.py                       # Ingeniería de características (4 variables IA)
│   └── validation.py                     # Validación de entradas individuales y CSV (9.4)
├── requirements.txt                      # Dependencias exactas para ejecución local y nube
└── README.md                             # Este archivo
```

---

## Ejecución Local (Requisito 9.5)

### Requisitos previos
- Python `3.10` a `3.12` (probado en Python `3.12.3`).
- `pip` actualizado.

### Pasos
1. Clonar o descargar el repositorio y abrir una terminal en la carpeta raíz del proyecto:
   ```bash
   cd "cs. datos final"
   ```
2. *(Opcional recomendado)* Crear y activar un entorno virtual:
   ```bash
   python -m venv .venv
   # En Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # En macOS / Linux:
   source .venv/bin/activate
   ```
3. Instalar las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
4. Ejecutar la aplicación web localmente:
   ```bash
   streamlit run app/app.py
   ```
5. Abrir en el navegador la dirección que imprime la terminal (por defecto `http://localhost:8501`).

### Re-ejecución del Cuaderno Jupyter (opcional)
Si deseas volver a ejecutar de principio a fin el cuaderno maestro con `SEED = 11`:
```bash
pip install jupyter ipykernel
jupyter notebook notebooks/Cuaderno_1_Proyecto_Grupo11.ipynb
```

---

## Despliegue en Streamlit Community Cloud (Requisito 9.1)
1. Subir esta carpeta completa a un repositorio **público** en GitHub (verificando que `app/app.py`, `src/`, `models/` y `requirements.txt` estén incluidos).
2. Ingresar a [https://share.streamlit.io/](https://share.streamlit.io/) e iniciar sesión con GitHub.
3. Hacer clic en **Create app** → seleccionar el repositorio, la rama (`main`) y como archivo principal indicar:
   ```text
   app/app.py
   ```
4. En **Advanced settings**, seleccionar **Python 3.12** (para compatibilidad exacta con `scikit-learn==1.9.1`).
5. Hacer clic en **Deploy!** y verificar la URL pública en una ventana de incógnito (sin iniciar sesión).
