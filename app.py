import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import google.generativeai as genai

# ═══════════════════════════════════════════
# CONFIGURACIÓN GENERAL
# ═══════════════════════════════════════════
st.set_page_config(page_title="Análisis Estadístico", layout="wide")
st.title("📊 Aplicación de Análisis Estadístico con IA")
st.markdown("---")

# ⚠️ Pon aquí tu API Key de Gemini
API_KEY = "AIzaSyD__boutF1bzhG9GXD84x0NGf2x7UCboSI"
genai.configure(api_key=API_KEY)
modelo_ia = genai.GenerativeModel("gemini-1.5-flash")

# ═══════════════════════════════════════════
# MÓDULO 1 — CARGA DE DATOS
# ═══════════════════════════════════════════
st.header("📂 Módulo 1: Carga de Datos")

opcion_carga = st.radio(
    "¿Cómo deseas cargar los datos?",
    ["📁 Subir archivo CSV", "🎲 Generar datos sintéticos"]
)

df = None

if opcion_carga == "📁 Subir archivo CSV":
    archivo = st.file_uploader("Sube tu archivo CSV", type=["csv"])
    if archivo is not None:
        df = pd.read_csv(archivo)
        st.success("✅ Archivo cargado correctamente")
        st.dataframe(df.head(10))

else:
    st.subheader("Parámetros para datos sintéticos")
    col1, col2, col3 = st.columns(3)
    with col1:
        n_sint = st.slider("Número de datos (n)", 30, 1000, 100)
    with col2:
        media_sint = st.number_input("Media", value=50.0)
    with col3:
        desv_sint = st.number_input("Desviación estándar", value=10.0)

    np.random.seed(42)
    datos_sint = np.random.normal(media_sint, desv_sint, n_sint)
    df = pd.DataFrame({"variable": datos_sint})
    st.success(f"✅ Se generaron {n_sint} datos sintéticos")
    st.dataframe(df.head(10))

st.markdown("---")

# ═══════════════════════════════════════════
# MÓDULO 2 — SELECCIÓN DE VARIABLE
# ═══════════════════════════════════════════
datos_var = None
variable  = None

if df is not None:
    st.header("🔢 Selección de Variable")
    columnas_numericas = df.select_dtypes(include=np.number).columns.tolist()

    if len(columnas_numericas) == 0:
        st.error("❌ El archivo no tiene columnas numéricas")
    else:
        variable  = st.selectbox("Selecciona la variable a analizar", columnas_numericas)
        datos_var = df[variable].dropna().values
        st.info(f"Variable seleccionada: **{variable}** | n = {len(datos_var)}")

st.markdown("---")

# ═══════════════════════════════════════════
# MÓDULO 3 — VISUALIZACIÓN DE DISTRIBUCIÓN
# ═══════════════════════════════════════════
if datos_var is not None:
    st.header("📈 Módulo 2: Visualización de Distribución")

    # Estadísticos
    media_v   = np.mean(datos_var)
    mediana_v = np.median(datos_var)
    desv_v    = np.std(datos_var)
    sesgo_v   = stats.skew(datos_var)
    curt_v    = stats.kurtosis(datos_var)
    n_v       = len(datos_var)

    # Métricas
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Media",     f"{media_v:.2f}")
    c2.metric("Mediana",   f"{mediana_v:.2f}")
    c3.metric("Desv. Est.",f"{desv_v:.2f}")
    c4.metric("Sesgo",     f"{sesgo_v:.2f}")
    c5.metric("Curtosis",  f"{curt_v:.2f}")

    # Gráficas
    col_g1, col_g2 = st.columns(2)

    with col_g1:
        st.subheader("Histograma + KDE")
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        sns.histplot(datos_var, kde=True, ax=ax1, color="steelblue", edgecolor="white")
        ax1.axvline(media_v,   color="red",    linestyle="--", label=f"Media={media_v:.2f}")
        ax1.axvline(mediana_v, color="orange", linestyle="--", label=f"Mediana={mediana_v:.2f}")
        ax1.set_xlabel(variable)
        ax1.set_ylabel("Frecuencia")
        ax1.legend()
        st.pyplot(fig1)

    with col_g2:
        st.subheader("Boxplot")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.boxplot(y=datos_var, ax=ax2, color="lightcoral")
        ax2.set_ylabel(variable)
        st.pyplot(fig2)

    # Interpretación automática
    st.subheader("🔍 Interpretación Automática de la Distribución")

    if abs(sesgo_v) < 0.5:
        st.success("✅ La distribución parece aproximadamente **normal** (sesgo bajo)")
    elif sesgo_v > 0.5:
        st.warning("⚠️ La distribución tiene **sesgo positivo** (cola hacia la derecha)")
    else:
        st.warning("⚠️ La distribución tiene **sesgo negativo** (cola hacia la izquierda)")

    q1_v  = np.percentile(datos_var, 25)
    q3_v  = np.percentile(datos_var, 75)
    iqr_v = q3_v - q1_v
    n_out = np.sum((datos_var < q1_v - 1.5*iqr_v) | (datos_var > q3_v + 1.5*iqr_v))

    if n_out > 0:
        st.warning(f"⚠️ Se detectaron **{n_out} outliers** en los datos")
    else:
        st.success("✅ No se detectaron outliers significativos")

    if n_v >= 30:
        st.success(f"✅ n = {n_v} ≥ 30, se cumple el supuesto de tamaño de muestra grande")
    else:
        st.error(f"❌ n = {n_v} < 30, el tamaño de muestra es pequeño para prueba Z")

st.markdown("---")

# ═══════════════════════════════════════════
# MÓDULO 4 — PRUEBA Z
# ═══════════════════════════════════════════
if datos_var is not None:
    st.header("🧪 Módulo 3: Prueba de Hipótesis (Prueba Z)")

    st.subheader("Definición de Hipótesis y Parámetros")
    col_p1, col_p2 = st.columns(2)

    with col_p1:
        mu0        = st.number_input("Media hipotética H₀ (μ₀)", value=50.0)
        sigma_pob  = st.number_input("Desviación estándar poblacional (σ)", value=10.0, min_value=0.01)
        alpha_val  = st.selectbox("Nivel de significancia (α)", [0.01, 0.05, 0.10])

    with col_p2:
        tipo_prueba = st.selectbox(
            "Tipo de prueba",
            ["Bilateral (H1: μ ≠ μ₀)", "Cola derecha (H1: μ > μ₀)", "Cola izquierda (H1: μ < μ₀)"]
        )
        st.markdown(f"**H₀:** μ = {mu0}")
        if "Bilateral"    in tipo_prueba: st.markdown(f"**H₁:** μ ≠ {mu0}")
        elif "derecha"    in tipo_prueba: st.markdown(f"**H₁:** μ > {mu0}")
        else:                             st.markdown(f"**H₁:** μ < {mu0}")

    if st.button("🔬 Ejecutar Prueba Z"):

        media_z = np.mean(datos_var)
        n_z     = len(datos_var)
        Z_calc  = (media_z - mu0) / (sigma_pob / np.sqrt(n_z))

        # p-value y valor crítico
        if "Bilateral" in tipo_prueba:
            p_val  = 2 * (1 - stats.norm.cdf(abs(Z_calc)))
            z_crit = stats.norm.ppf(1 - alpha_val / 2)
            rechazar = abs(Z_calc) > z_crit
        elif "derecha" in tipo_prueba:
            p_val  = 1 - stats.norm.cdf(Z_calc)
            z_crit = stats.norm.ppf(1 - alpha_val)
            rechazar = Z_calc > z_crit
        else:
            p_val  = stats.norm.cdf(Z_calc)
            z_crit = stats.norm.ppf(alpha_val)
            rechazar = Z_calc < z_crit

        # Resultados numéricos
        st.subheader("📊 Resultados")
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Media muestral", f"{media_z:.4f}")
        r2.metric("Estadístico Z",  f"{Z_calc:.4f}")
        r3.metric("p-value",        f"{p_val:.4f}")
        r4.metric("Z crítico",      f"{z_crit:.4f}")

        if rechazar:
            st.error(f"❌ Se **RECHAZA H₀** — p-value ({p_val:.4f}) < α ({alpha_val})")
        else:
            st.success(f"✅ **No se rechaza H₀** — p-value ({p_val:.4f}) ≥ α ({alpha_val})")

        # Curva normal
        st.subheader("📉 Curva Normal con Zona de Rechazo")
        fig3, ax3 = plt.subplots(figsize=(10, 4))
        x_vals = np.linspace(-4, 4, 400)
        y_vals = stats.norm.pdf(x_vals)
        ax3.plot(x_vals, y_vals, "b-", linewidth=2, label="Distribución Normal")

        if "Bilateral" in tipo_prueba:
            ax3.fill_between(x_vals, y_vals, where=(x_vals <= -z_crit),
                             color="red", alpha=0.4, label="Zona de rechazo")
            ax3.fill_between(x_vals, y_vals, where=(x_vals >= z_crit),
                             color="red", alpha=0.4)
            ax3.fill_between(x_vals, y_vals, where=((x_vals > -z_crit) & (x_vals < z_crit)),
                             color="green", alpha=0.2, label="Zona de no rechazo")
            ax3.axvline( z_crit, color="red",    linestyle="--", linewidth=1.5)
            ax3.axvline(-z_crit, color="red",    linestyle="--", linewidth=1.5)
        elif "derecha" in tipo_prueba:
            ax3.fill_between(x_vals, y_vals, where=(x_vals >= z_crit),
                             color="red", alpha=0.4, label="Zona de rechazo")
            ax3.fill_between(x_vals, y_vals, where=(x_vals < z_crit),
                             color="green", alpha=0.2, label="Zona de no rechazo")
            ax3.axvline(z_crit, color="red", linestyle="--", linewidth=1.5)
        else:
            ax3.fill_between(x_vals, y_vals, where=(x_vals <= z_crit),
                             color="red", alpha=0.4, label="Zona de rechazo")
            ax3.fill_between(x_vals, y_vals, where=(x_vals > z_crit),
                             color="green", alpha=0.2, label="Zona de no rechazo")
            ax3.axvline(z_crit, color="red", linestyle="--", linewidth=1.5)

        ax3.axvline(Z_calc, color="orange", linestyle="-", linewidth=2.5,
                    label=f"Z calculado = {Z_calc:.3f}")
        ax3.set_xlabel("Z")
        ax3.set_ylabel("Densidad")
        ax3.set_title("Distribución Normal Estándar")
        ax3.legend()
        st.pyplot(fig3)

        # ═══════════════════════════════════════════
        # MÓDULO 5 — ASISTENTE IA GEMINI
        # ═══════════════════════════════════════════
        st.markdown("---")
        st.header("🤖 Módulo 4: Asistente de IA (Gemini)")

        if st.button("💬 Consultar a Gemini"):
            prompt_ia = f"""
Se realizó una prueba Z de hipótesis con los siguientes parámetros:
- Media muestral: {media_z:.4f}
- Media hipotética (H0): {mu0}
- Tamaño de muestra (n): {n_z}
- Desviación estándar poblacional (σ): {sigma_pob}
- Nivel de significancia (α): {alpha_val}
- Tipo de prueba: {tipo_prueba}
- Estadístico Z calculado: {Z_calc:.4f}
- p-value: {p_val:.4f}
- Sesgo de la distribución: {sesgo_v:.4f}
- Curtosis: {curt_v:.4f}

¿Se rechaza H0? Explica la decisión estadística de forma clara,
menciona si los supuestos de la prueba Z son razonables y
qué podemos inferir de estos resultados.
"""
            with st.spinner("Consultando a Gemini, espera un momento..."):
                try:
                    respuesta_ia = modelo_ia.generate_content(prompt_ia)
                    st.info(respuesta_ia.text)
                except Exception as e:
                    st.error(f"Error al consultar Gemini: {e}")

        # Comparación con decisión del estudiante
        st.subheader("🎯 ¿Cuál es tu decisión?")
        decision_est = st.radio(
            "Basándote en los resultados, ¿cuál es tu conclusión?",
            ["Rechazar H₀", "No rechazar H₀"]
        )

        if st.button("✅ Comparar mi decisión"):
            decision_auto = "Rechazar H₀" if rechazar else "No rechazar H₀"
            if decision_est == decision_auto:
                st.success(f"✅ ¡Correcto! Tu decisión coincide con el resultado automático: **{decision_auto}**")
            else:
                st.warning(f"⚠️ Tu decisión fue **{decision_est}** pero el resultado automático es **{decision_auto}**. Revisa los parámetros.")