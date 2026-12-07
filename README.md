# 🌱 AgroIA Colombia — Sistema Inteligente de Evaluación Agro-Financiera y Asistencia Normativa

**Proyecto Integrador de Aula — Asignatura: Inteligencia Artificial 1**  
**Programa:** Ingeniería de Sistemas | **Contexto:** Sector Agropecuario Colombiano

## 1. Descripción del Problema e Impacto
En Colombia, más del 70% de los pequeños productores rurales enfrentan dificultades para acceder a crédito formal y mitigar riesgos climáticos debido a evaluaciones financieras tradicionales que ignoran variables agroclimáticas y de asociatividad. **AgroIA Colombia** resuelve esta brecha integrando cuatro paradigmas de Inteligencia Artificial en una aplicación web accesible.

## 2. Arquitectura Técnica Implementada
1. **Preprocesamiento Riguroso (`Zero Data Leakage`):** Partición estratificada 80/20 previa al escalamiento (`StandardScaler`) y codificación (`OneHotEncoder`), evitando fuga de datos entre entrenamiento y prueba.
2. **Aprendizaje Supervisado (`RandomForestClassifier`):** Clasificación de riesgo agro-financiero (`Accuracy: 92.78%`, `F1-Score: 0.931`).
3. **Deep Learning (`MLPClassifier`):** Red neuronal multicapa `(64, 32, 16)` con activación `ReLU`, regularización L2 ($\alpha=0.01$) y `Early Stopping` (`Accuracy: 83.89%`, `F1-Score: 0.857`).
4. **Aprendizaje No Supervisado (`K-Means`, $K=3$):** Segmentación automática de 900 productores en 3 tipologías productivas (`Silhouette Score: 0.415`).
5. **Pipeline RAG + Agente Autónomo (`AgroAgent`):** Recuperación semántica TF-IDF + Similitud Coseno sobre normativa colombiana (**CONPES 3975**, **Ley 1581 de 2012**, **Circular SIC 002/2024**, **FINAGRO**, **ICA**) orquestada por un agente con ejecución dinámica de herramientas.

## 3. Ejecución Local y Despliegue
```bash
git clone [https://github.com/TU_USUARIO/agroia-colombia-integrador.git](https://github.com/TU_USUARIO/agroia-colombia-integrador.git)
cd agroia-colombia-integrador
pip install -r requirements.txt
streamlit run app.py