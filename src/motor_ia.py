import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score, silhouette_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CAT_COLS = ['departamento', 'cultivo']
NUM_COLS = [
    'hectareas', 'altitud_msnm', 'precipitacion_mm',
    'humedad_suelo_pct', 'acceso_riego', 'asociatividad', 'puntaje_crediticio'
]
KM_COLS = ['hectareas', 'acceso_riego', 'asociatividad', 'puntaje_crediticio']


def generar_y_guardar_dataset(ruta_csv="data/agro_colombia_depurado.csv", n=900, seed=42):
    """Genera y depura el dataset del sector agropecuario colombiano."""
    if os.path.exists(ruta_csv):
        return pd.read_csv(ruta_csv)

    os.makedirs(os.path.dirname(ruta_csv), exist_ok=True)
    rng = np.random.default_rng(seed)

    departamentos = [
        'Antioquia', 'Boyacá', 'Cundinamarca', 'Huila',
        'Tolima', 'Nariño', 'Santander', 'Meta'
    ]
    cultivos = ['Café', 'Papa', 'Cacao', 'Plátano', 'Aguacate Hass']

    # Tres perfiles productivos latentes para segmentación K-Means realista
    perfil = rng.choice([0, 1, 2], size=n, p=[0.40, 0.35, 0.25])
    dept = rng.choice(departamentos, size=n, p=[0.18, 0.14, 0.15, 0.14, 0.11, 0.10, 0.10, 0.08])
    cultivo = rng.choice(cultivos, size=n, p=[0.30, 0.22, 0.18, 0.16, 0.14])

    hectareas = np.where(
        perfil == 0, rng.normal(2.2, 0.8, n),
        np.where(perfil == 1, rng.normal(5.5, 1.5, n), rng.normal(14.0, 3.0, n))
    ).clip(0.5, 25.0).round(2)

    acceso_riego = np.where(
        perfil == 0, rng.choice([0, 1], n, p=[0.85, 0.15]),
        np.where(perfil == 1, rng.choice([0, 1], n, p=[0.30, 0.70]), rng.choice([0, 1], n, p=[0.10, 0.90]))
    )
    asociatividad = np.where(
        perfil == 0, rng.choice([0, 1], n, p=[0.80, 0.20]),
        np.where(perfil == 1, rng.choice([0, 1], n, p=[0.25, 0.75]), rng.choice([0, 1], n, p=[0.15, 0.85]))
    )
    puntaje_crediticio = np.where(
        perfil == 0, rng.normal(520, 55, n),
        np.where(perfil == 1, rng.normal(660, 50, n), rng.normal(770, 45, n))
    ).clip(320, 890).round(0)

    altitud_msnm = rng.normal(1750, 500, size=n).clip(200, 3200).round(0)
    precipitacion_mm = rng.normal(165, 50, size=n).clip(40, 380).round(1)
    humedad_suelo = rng.uniform(25, 82, size=n).round(1)

    score_riesgo = (
        0.022 * np.abs(precipitacion_mm - 165)
        + 0.025 * np.abs(humedad_suelo - 54)
        - 0.85 * acceso_riego
        - 0.65 * asociatividad
        - 0.010 * (puntaje_crediticio - 620)
        + rng.normal(0, 0.28, size=n)
    )
    riesgo_alto = (score_riesgo > 0.20).astype(int)

    df = pd.DataFrame({
        'departamento': dept,
        'cultivo': cultivo,
        'hectareas': hectareas,
        'altitud_msnm': altitud_msnm,
        'precipitacion_mm': precipitacion_mm,
        'humedad_suelo_pct': humedad_suelo,
        'acceso_riego': acceso_riego,
        'asociatividad': asociatividad,
        'puntaje_crediticio': puntaje_crediticio,
        'riesgo_alto': riesgo_alto
    })

    # Asegurar integridad y cero nulos/duplicados
    df = df.drop_duplicates().dropna().reset_index(drop=True)
    df.to_csv(ruta_csv, index=False)
    return df


class SistemaAgroIA:
    """Orquestador de ML Supervisado, Deep Learning, K-Means, RAG y Agente Autónomo."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self._entrenar_modelos()
        self._inicializar_rag()

    def _entrenar_modelos(self):
        X = self.df[CAT_COLS + NUM_COLS]
        y = self.df['riesgo_alto']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        def crear_preprocesador():
            return ColumnTransformer([
                ('num', StandardScaler(), NUM_COLS),
                ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), CAT_COLS)
            ])

        # 1. Aprendizaje Supervisado (Random Forest)
        self.modelo_rf = Pipeline([
            ('prep', crear_preprocesador()),
            ('clf', RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42))
        ])
        self.modelo_rf.fit(X_train, y_train)
        pred_rf = self.modelo_rf.predict(X_test)

        # 2. Red Neuronal Profunda (Perceptrón Multicapa MLP)
        self.modelo_mlp = Pipeline([
            ('prep', crear_preprocesador()),
            ('mlp', MLPClassifier(
                hidden_layer_sizes=(64, 32, 16),
                activation='relu',
                alpha=0.01,
                max_iter=300,
                early_stopping=True,
                validation_fraction=0.15,
                random_state=42
            ))
        ])
        self.modelo_mlp.fit(X_train, y_train)
        pred_mlp = self.modelo_mlp.predict(X_test)

        # 3. Aprendizaje No Supervisado (K-Means)
        self.scaler_km = StandardScaler()
        X_km = self.scaler_km.fit_transform(self.df[KM_COLS])
        self.modelo_km = KMeans(n_clusters=3, random_state=42, n_init=10)
        self.df['cluster'] = self.modelo_km.fit_predict(X_km)

        # Ordenar etiquetas de clúster de menor a mayor área promedio para interpretación clara
        orden = self.df.groupby('cluster')['hectareas'].mean().sort_values().index.tolist()
        mapa_clusters = {
            orden[0]: "Clúster 0: Agricultura Familiar Vulnerable",
            orden[1]: "Clúster 1: Productor en Transición Tecnificada",
            orden[2]: "Clúster 2: Productor Comercial Consolidado"
        }
        self.mapa_clusters = mapa_clusters
        self.df['segmento'] = self.df['cluster'].map(mapa_clusters)

        self.metricas = {
            'rf_acc': accuracy_score(y_test, pred_rf),
            'rf_f1': f1_score(y_test, pred_rf),
            'mlp_acc': accuracy_score(y_test, pred_mlp),
            'mlp_f1': f1_score(y_test, pred_mlp),
            'mlp_loss_curve': self.modelo_mlp.named_steps['mlp'].loss_curve_,
            'km_silhouette': silhouette_score(X_km, self.df['cluster'])
        }

    def _inicializar_rag(self):
        self.corpus_normativo = [
            {
                "codigo": "CONPES 3975 (2019)",
                "titulo": "Política Nacional para la Transformación Digital e Inteligencia Artificial en Colombia",
                "texto": (
                    "Define los principios éticos para la IA en Colombia: transparencia, explicabilidad, "
                    "equidad regional y supervisión humana. Impulsa la adopción de analítica avanzada "
                    "para cerrar brechas de productividad en el sector agropecuario y rural."
                )
            },
            {
                "codigo": "Ley 1581 de 2012",
                "titulo": "Régimen General de Protección de Datos Personales (Habeas Data)",
                "texto": (
                    "Exige autorización previa, expresa e informada del productor rural antes de recolectar "
                    "datos personales o financieros. Garantiza el derecho a conocer, actualizar y rectificar "
                    "la información y prohíbe decisiones automatizadas opacas sin derecho a revisión humana."
                )
            },
            {
                "codigo": "Circular Externa 002 de 2024 (SIC)",
                "titulo": "Lineamientos de la Superintendencia de Industria y Comercio sobre IA y Datos",
                "texto": (
                    "Establece deberes de responsabilidad demostrada (accountability), privacidad desde el "
                    "diseño, minimización de datos y auditorías periódicas de sesgos algorítmicos en sistemas "
                    "de Inteligencia Artificial que impacten ciudadanos en Colombia."
                )
            },
            {
                "codigo": "FINAGRO - ICR y FAG",
                "titulo": "Líneas de Crédito Agropecuario e Incentivo a la Capitalización Rural",
                "texto": (
                    "FINAGRO ofrece tasas subsidiadas para pequeños productores destinados a sistemas de riego, "
                    "drenaje, adecuación de tierras y certificación sanitaria. Los productores asociados cuentan "
                    "con respaldo del Fondo Agropecuario de Garantías (FAG) hasta del 80% del crédito."
                )
            },
            {
                "codigo": "Resolución ICA 30021 de 2017",
                "titulo": "Certificación en Buenas Prácticas Agrícolas (BPA)",
                "texto": (
                    "Establece los estándares técnicos de manejo hídrico, monitoreo de humedad del suelo, "
                    "trazabilidad de insumos y gestión de riesgo agroclimático requeridos para acceder a "
                    "mercados especializados y exportación agrícola desde Colombia."
                )
            }
        ]
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2))
        textos = [f"{d['codigo']} {d['titulo']} {d['texto']}" for d in self.corpus_normativo]
        self.matriz_docs = self.vectorizer.fit_transform(textos)

    def predecir_caso(self, datos_dict: dict) -> dict:
        df_nuevo = pd.DataFrame([datos_dict])
        prob_rf = float(self.modelo_rf.predict_proba(df_nuevo)[0][1])
        prob_mlp = float(self.modelo_mlp.predict_proba(df_nuevo)[0][1])
        prob_ensamble = 0.5 * prob_rf + 0.5 * prob_mlp

        X_km_nuevo = self.scaler_km.transform(df_nuevo[KM_COLS])
        cid = int(self.modelo_km.predict(X_km_nuevo)[0])
        segmento = self.mapa_clusters[cid]

        return {
            "prob_rf": prob_rf,
            "prob_mlp": prob_mlp,
            "prob_ensamble": prob_ensamble,
            "riesgo_etiqueta": "ALTO RIESGO" if prob_ensamble >= 0.50 else "BAJO RIESGO",
            "segmento_kmeans": segmento
        }

    def recuperar_rag(self, consulta: str, top_k: int = 2) -> list:
        q_vec = self.vectorizer.transform([consulta])
        sims = cosine_similarity(q_vec, self.matriz_docs).ravel()
        indices = np.argsort(sims)[::-1][:top_k]
        resultados = []
        for idx in indices:
            if sims[idx] > 0.04:
                item = self.corpus_normativo[idx].copy()
                item["similitud"] = float(sims[idx])
                resultados.append(item)
        return resultados

    def auditar_sesgo_regional(self) -> pd.DataFrame:
        df_eval = self.df.copy()
        df_eval['pred_mlp'] = self.modelo_mlp.predict(df_eval[CAT_COLS + NUM_COLS])
        resumen = df_eval.groupby('departamento').agg(
            total_productores=('riesgo_alto', 'count'),
            riesgo_real_pct=('riesgo_alto', lambda s: round(s.mean() * 100, 1)),
            riesgo_predicho_mlp_pct=('pred_mlp', lambda s: round(s.mean() * 100, 1))
        ).reset_index()
        resumen['brecha_pct'] = (resumen['riesgo_predicho_mlp_pct'] - resumen['riesgo_real_pct']).round(1)
        return resumen

    def ejecutar_agente_autonomo(self, consulta_usuario: str, perfil_finca: dict) -> dict:
        """Agente autónomo con planificación y ejecución dinámica de herramientas."""
        traza = []
        q_lower = consulta_usuario.lower()

        # Paso 1: Percepción e intención
        traza.append({
            "paso": "1. Planificación del Agente",
            "detalle": f"Analizando consulta: '{consulta_usuario}' junto con los parámetros activos de la finca ({perfil_finca['cultivo']} en {perfil_finca['departamento']})."
        })

        herramientas_usadas = []
        resultados_tools = {}

        # Decisión autónoma de herramientas según intención
        if any(k in q_lower for k in ['riesgo', 'crédito', 'credito', 'viable', 'evaluar', 'finca', 'predic']):
            res_pred = self.predecir_caso(perfil_finca)
            herramientas_usadas.append("Herramienta_Prediccion_RF_MLP")
            resultados_tools["prediccion"] = res_pred
            traza.append({
                "paso": "2. Ejecución Tool -> Evaluador Supervisado + Red Neuronal MLP",
                "detalle": f"Riesgo RF: {res_pred['prob_rf']*100:.1f}% | Riesgo Red Neuronal MLP: {res_pred['prob_mlp']*100:.1f}% -> Dictamen: {res_pred['riesgo_etiqueta']}."
            })

        if any(k in q_lower for k in ['segmento', 'grupo', 'cluster', 'clúster', 'perfil', 'tipología', 'finca']):
            res_pred = resultados_tools.get("prediccion") or self.predecir_caso(perfil_finca)
            herramientas_usadas.append("Herramienta_Segmentacion_KMeans")
            resultados_tools["segmento"] = res_pred["segmento_kmeans"]
            traza.append({
                "paso": "3. Ejecución Tool -> Segmentador No Supervisado K-Means",
                "detalle": f"Finca asignada a: {res_pred['segmento_kmeans']}."
            })

        if any(k in q_lower for k in ['sesgo', 'equidad', 'justicia', 'departamento', 'discrimin']):
            df_sesgo = self.auditar_sesgo_regional()
            disparidad = df_sesgo['riesgo_predicho_mlp_pct'].max() - df_sesgo['riesgo_predicho_mlp_pct'].min()
            herramientas_usadas.append("Herramienta_Auditoria_Sesgo_Regional")
            resultados_tools["disparidad"] = disparidad
            traza.append({
                "paso": "4. Ejecución Tool -> Auditor de Equidad Regional",
                "detalle": f"Disparidad máxima interdepartamental medida: {disparidad:.1f} puntos porcentuales."
            })

        # Siempre consulta RAG normativo para fundamentar la respuesta en ley/técnica colombiana
        docs_rag = self.recuperar_rag(consulta_usuario + " " + perfil_finca['cultivo'], top_k=2)
        if not docs_rag:
            docs_rag = self.recuperar_rag("FINAGRO riego asociatividad Ley 1581", top_k=2)
        herramientas_usadas.append("Herramienta_RAG_Normativa_Colombia")
        resultados_tools["rag"] = docs_rag
        traza.append({
            "paso": "5. Ejecución Tool -> Pipeline RAG (Recuperación Documental)",
            "detalle": "Fuentes recuperadas: " + ", ".join([f"{d['codigo']} (sim={d['similitud']:.2f})" for d in docs_rag])
        })

        # Síntesis final generada a partir de las observaciones reales
        pred_info = resultados_tools.get("prediccion") or self.predecir_caso(perfil_finca)
        recomendacion_riego = (
            "Se recomienda postular a líneas de subsidio FINAGRO-ICR para implementar riego tecnificado y fortalecer la asociatividad."
            if perfil_finca["acceso_riego"] == 0 else
            "La finca cuenta con sistema de riego activo, factor clave que mitiga su vulnerabilidad climática."
        )
        citas_str = "\n".join([f"- **{d['codigo']} ({d['titulo']}):** {d['texto']}" for d in docs_rag])

        respuesta_final = (
            f"### Dictamen Técnico del Agente Autónomo AgroIA\n"
            f"* **Evaluación de Riesgo (Ensamble RF + Red Neuronal MLP):** **{pred_info['riesgo_etiqueta']}** "
            f"(Probabilidad de siniestro/mora: **{pred_info['prob_ensamble']*100:.1f}%**; MLP: {pred_info['prob_mlp']*100:.1f}%, RF: {pred_info['prob_rf']*100:.1f}%).\n"
            f"* **Tipología Productiva (K-Means):** **{pred_info['segmento_kmeans']}**.\n"
            f"* **Acción Técnica Recomendada:** {recomendacion_riego}\n\n"
            f"#### Sustento Normativo y Técnico Recuperado (RAG):\n{citas_str}"
        )

        return {
            "herramientas_usadas": herramientas_usadas,
            "traza": traza,
            "respuesta": respuesta_final
        }