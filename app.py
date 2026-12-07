import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from src.motor_ia import generar_y_guardar_dataset, SistemaAgroIA

st.set_page_config(
    page_title="AgroIA Colombia | Proyecto Integrador IA 1",
    page_icon="🌱",
    layout="wide"
)

@st.cache_resource
def cargar_sistema():
    df = generar_y_guardar_dataset("data/agro_colombia_depurado.csv")
    return SistemaAgroIA(df)

sistema = cargar_sistema()

# Encabezado Principal
st.title("🌱 AgroIA Colombia: Inteligencia Artificial Aplicada al Sector Rural")
st.markdown(
    "**Proyecto Integrador de Aula — Inteligencia Artificial 1** | "
    "Integración de **Aprendizaje Supervisado (Random Forest)**, **Deep Learning (Red Neuronal MLP)**, "
    "**Aprendizaje No Supervisado (K-Means)**, **Pipeline RAG** y **Agente Autónomo con Herramientas**."
)

# Panel Lateral: Parámetros de Inferencia en Tiempo Real
st.sidebar.header("🚜 Parámetros de la Finca (Inferencia en Vivo)")
departamento = st.sidebar.selectbox(
    "Departamento",
    ['Antioquia', 'Boyacá', 'Cundinamarca', 'Huila', 'Tolima', 'Nariño', 'Santander', 'Meta']
)
cultivo = st.sidebar.selectbox(
    "Cultivo Principal",
    ['Café', 'Papa', 'Cacao', 'Plátano', 'Aguacate Hass']
)
hectareas = st.sidebar.slider("Área Cultivada (Hectáreas)", 0.5, 25.0, 3.5, 0.5)
altitud = st.sidebar.slider("Altitud (m.s.n.m.)", 200, 3200, 1750, 50)
precipitacion = st.sidebar.slider("Precipitación Mensual (mm)", 40.0, 380.0, 165.0, 5.0)
humedad = st.sidebar.slider("Humedad del Suelo (%)", 20.0, 85.0, 52.0, 1.0)
acceso_riego = st.sidebar.radio("¿Cuenta con Sistema de Riego?", [1, 0], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
asociatividad = st.sidebar.radio("¿Pertenece a Asociación/Cooperativa?", [1, 0], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
puntaje_cred = st.sidebar.slider("Puntaje Crediticio Rural", 320, 890, 640, 10)

perfil_actual = {
    'departamento': departamento,
    'cultivo': cultivo,
    'hectareas': float(hectareas),
    'altitud_msnm': float(altitud),
    'precipitacion_mm': float(precipitacion),
    'humedad_suelo_pct': float(humedad),
    'acceso_riego': int(acceso_riego),
    'asociatividad': int(asociatividad),
    'puntaje_crediticio': float(puntaje_cred)
}

# Métricas Globales del Backend
m = sistema.metricas
col1, col2, col3, col4 = st.columns(4)
col1.metric("Random Forest (Accuracy)", f"{m['rf_acc']*100:.2f}%", f"F1: {m['rf_f1']:.3f}")
col2.metric("Red Neuronal MLP (Accuracy)", f"{m['mlp_acc']*100:.2f}%", f"F1: {m['mlp_f1']:.3f}")
col3.metric("K-Means (Silhouette Score)", f"{m['km_silhouette']:.3f}", "K = 3 Clústeres")
col4.metric("Dataset Depurado", f"{len(sistema.df)} registros", "Zero Data Leakage")

st.divider()

# Pestañas Funcionales
tab1, tab2, tab3, tab4 = st.tabs([
    "1️⃣ Inferencia ML & Red Neuronal",
    "2️⃣ Segmentación No Supervisada (K-Means)",
    "3️⃣ Agente Autónomo & Pipeline RAG",
    "4️⃣ Auditoría de Sesgo y Ley de IA"
])

with tab1:
    st.subheader("Evaluación de Riesgo Agro-Financiero en Tiempo Real")
    res = sistema.predecir_caso(perfil_actual)

    c1, c2, c3 = st.columns(3)
    c1.metric("Probabilidad Riesgo (Random Forest)", f"{res['prob_rf']*100:.2f}%")
    c2.metric("Probabilidad Riesgo (Red Neuronal MLP)", f"{res['prob_mlp']*100:.2f}%")
    c3.metric("Dictamen Final Ensamble", res['riesgo_etiqueta'], f"Riesgo medio: {res['prob_ensamble']*100:.2f}%")

    if res['riesgo_etiqueta'] == "ALTO RIESGO":
        st.error(f"⚠️ Alerta: El productor presenta un riesgo estimado del {res['prob_ensamble']*100:.1f}%. Se sugiere mitigación hídrica y respaldo FAG.")
    else:
        st.success(f"✅ Viable: El productor presenta bajo riesgo ({res['prob_ensamble']*100:.1f}%). Apto para crédito rural ordinario.")

    st.markdown("#### Curva de Convergencia de la Red Neuronal Profunda (`MLPClassifier: 64 -> 32 -> 16`)")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.plot(m['mlp_loss_curve'], color='#0d9488', linewidth=2.2, label='Pérdida de Entrenamiento (Log-Loss)')
    ax.set_title("Evolución del Aprendizaje de la Red Neuronal (ReLU + Early Stopping)", fontsize=10, fontweight='bold')
    ax.set_xlabel("Épocas / Iteraciones")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.3)
    ax.legend()
    st.pyplot(fig)

with tab2:
    st.subheader("Tipologías de Productores Descubiertas sin Etiquetas (K-Means, K=3)")
    res_seg = sistema.predecir_caso(perfil_actual)
    st.info(f"📍 **Clasificación de la finca actual:** `{res_seg['segmento_kmeans']}`")

    fig2, ax2 = plt.subplots(figsize=(8.5, 4))
    for seg_name, grupo in sistema.df.groupby('segmento'):
        ax2.scatter(grupo['hectareas'], grupo['puntaje_crediticio'], label=seg_name, alpha=0.7, s=35)
    ax2.scatter(
        [hectareas], [puntaje_cred],
        color='red', marker='*', s=260, edgecolor='black', zorder=10, label='Finca Evaluada Actual'
    )
    ax2.set_xlabel("Hectáreas Cultivadas")
    ax2.set_ylabel("Puntaje Crediticio Rural")
    ax2.set_title("Segmentación K-Means: Área vs. Perfil Crediticio", fontweight='bold')
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)
    st.pyplot(fig2)

    st.dataframe(
        sistema.df.groupby('segmento')[['hectareas', 'acceso_riego', 'asociatividad', 'puntaje_crediticio', 'riesgo_alto']].mean().round(2),
        use_container_width=True
    )

with tab3:
    st.subheader("Agente Autónomo con Ejecución de Herramientas y RAG Normativo")
    st.write(
        "El agente analiza tu pregunta, decide autónomamente qué herramientas matemáticas o normativas "
        "invocar y construye una respuesta fundamentada en documentos oficiales colombianos."
    )
    consulta = st.text_input(
        "Escribe tu consulta para el Agente Autónomo:",
        value="Evalúa el riesgo y segmento de esta finca, y dime qué incentivos FINAGRO o leyes de protección de datos aplican."
    )
    if st.button("🚀 Ejecutar Agente Autónomo"):
        salida_agente = sistema.ejecutar_agente_autonomo(consulta, perfil_actual)
        st.markdown("**Herramientas seleccionadas autónomamente:** `" + "`, `".join(salida_agente["herramientas_usadas"]) + "`")
        with st.expander("🔍 Ver Traza de Razonamiento del Agente (Thought -> Action -> Observation)", expanded=True):
            for paso in salida_agente["traza"]:
                st.markdown(f"- **{paso['paso']}:** {paso['detalle']}")
        st.markdown(salida_agente["respuesta"])

with tab4:
    st.subheader("Auditoría de Equidad Algorítmica y Cumplimiento Legal en Colombia")
    df_auditoria = sistema.auditar_sesgo_regional()
    disparidad = df_auditoria['riesgo_predicho_mlp_pct'].max() - df_auditoria['riesgo_predicho_mlp_pct'].min()

    st.metric("Disparidad Regional Máxima (Paridad Demográfica)", f"{disparidad:.1f} pp", "Umbral ético recomendado: < 15.0 pp")
    st.dataframe(df_auditoria, use_container_width=True)

    st.markdown(
        """
        ### Marco Legal y Gobernanza de IA Aplicado en Colombia
        1. **CONPES 3975 de 2019 (Política Nacional de Transformación Digital e IA):** Garantiza transparencia, explicabilidad de las predicciones y cierre de brechas tecnológicas en territorios rurales.
        2. **Ley 1581 de 2012 (Habeas Data):** Exige consentimiento informado del productor rural, finalidad legítima y supervisión humana antes de tomar decisiones crediticias automatizadas.
        3. **Circular Externa 002 de 2024 (Superintendencia de Industria y Comercio - SIC):** Obliga a aplicar privacidad desde el diseño, minimización de datos y auditorías periódicas de sesgos regionales como la mostrada en esta pestaña.
        """
    )