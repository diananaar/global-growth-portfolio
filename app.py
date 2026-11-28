
# ==========================================================
# GLOBAL GROWTH PORTFOLIO
# DASHBOARD INTERACTIVO DE ANALISIS FINANCIERO
# ==========================================================

import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from scipy import stats
from scipy.stats import norm
from urllib.request import urlopen
from io import BytesIO


# ==========================================================
# 0. CONFIGURACION GENERAL
# ==========================================================

st.set_page_config(
    page_title="Global Growth Portfolio",
    page_icon="📈",
    layout="wide"
)

AZUL = "#38BDF8"
VERDE = "#34D399"
ROJO = "#EF4444"
GRIS = "#94A3B8"
BLANCO = "#F1F5F9"

DIAS_ANIO = 252

colores = {
    "AAPL": "#38BDF8",
    "MSFT": "#F4B942",
    "GOOGL": "#A78BFA",
    "Portafolio": "#34D399",
    "SPY": "#94A3B8"
}


# ==========================================================
# PORTADA ACADEMICA
# ==========================================================

st.markdown(
    '<p style="text-align:center;color:#94A3B8;font-size:18px;">INSTITUTO TECNOLÓGICO METROPOLITANO</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<h1 style="text-align:center;color:#38BDF8;font-size:42px;">GLOBAL GROWTH PORTFOLIO</h1>',
    unsafe_allow_html=True
)

st.markdown(
    '<p style="text-align:center;color:#F1F5F9;font-size:20px;">Diana Marcela Naar Álvarez</p>',
    unsafe_allow_html=True
)

st.markdown(
    '<p style="text-align:center;color:#94A3B8;font-size:18px;">2026</p>',
    unsafe_allow_html=True
)

st.subheader("Objetivo")

st.write(
    "Analizar el comportamiento financiero de un portafolio "
    "de inversión conformado por Apple, Microsoft y Alphabet, "
    "mediante herramientas de programación, estadística y "
    "visualización interactiva, con el propósito de evaluar "
    "su rentabilidad, riesgo y diversificación frente al "
    "benchmark SPY, facilitando la interpretación de los "
    "resultados y la toma de decisiones financieras."
)

st.divider()


# ==========================================================
# 1. DEFINICION DEL PORTAFOLIO
# ==========================================================

nombre_portafolio = "Global Growth Portfolio"

activos = ["AAPL", "MSFT", "GOOGL"]

benchmark = "SPY"

info_activos = {
    "AAPL": ("Apple", "Tecnología"),
    "MSFT": ("Microsoft", "Tecnología"),
    "GOOGL": ("Alphabet", "Comunicaciones")
}

pesos = pd.Series(
    [1/3, 1/3, 1/3],
    index=activos
)

hoy = pd.Timestamp.now(
    tz="America/New_York"
).normalize().date()


# ==========================================================
# MENU LATERAL
# ==========================================================

st.sidebar.title("Configuración del portafolio")

inicio = st.sidebar.date_input(
    "Fecha inicial",
    value=(
        pd.Timestamp(hoy) -
        pd.DateOffset(years=2, days=7)
    ).date(),
    max_value=hoy
)

fin = st.sidebar.date_input(
    "Fecha final",
    value=hoy,
    max_value=hoy
)

capital = st.sidebar.number_input(
    "Capital inicial (USD)",
    min_value=100,
    value=10000,
    step=500
)

st.sidebar.divider()

st.sidebar.subheader("Activos seleccionados")

st.sidebar.write("🍎 Apple — AAPL")
st.sidebar.write("💻 Microsoft — MSFT")
st.sidebar.write("🌐 Alphabet — GOOGL")

st.sidebar.write("**Benchmark:** SPY")

st.sidebar.subheader("Ponderaciones")

for activo in activos:
    st.sidebar.write(
        f"{activo}: {pesos[activo]:.2%}"
    )

st.sidebar.caption(
    "Portafolio con ponderaciones iguales "
    "y rebalanceo diario."
)

if inicio >= fin:
    st.error("La fecha inicial debe ser anterior a la final.")
    st.stop()


# ==========================================================
# 2. DESCARGA Y LIMPIEZA DE DATOS
# ==========================================================

@st.cache_data(ttl=3600, show_spinner=False)
def descargar_datos(fecha_inicio, fecha_fin):

    datos = yf.download(
        activos + [benchmark],
        start=fecha_inicio,
        end=pd.Timestamp(fecha_fin) + pd.Timedelta(days=1),
        auto_adjust=True,
        progress=False
    )

    cierre = datos["Close"].reindex(
        columns=activos + [benchmark]
    )

    cierre = cierre.sort_index()

    faltantes = cierre.isna().sum()

    filas_originales = len(cierre)

    cierre = cierre.dropna()

    cierre = cierre[
        (cierre > 0).all(axis=1)
    ]

    return cierre, faltantes, filas_originales


try:

    with st.spinner("Descargando información financiera..."):

        precios, faltantes, filas_originales = (
            descargar_datos(inicio, fin)
        )

except Exception:

    st.error(
        "No fue posible descargar los datos de Yahoo Finance. "
        "Intenta actualizar la página más tarde."
    )

    st.stop()

if len(precios) < 5:

    st.warning(
        "No hay suficientes observaciones para realizar "
        "el análisis. Selecciona un período más amplio."
    )

    st.stop()

if len(precios) < 252:

    st.info(
        "El período seleccionado contiene menos de un año "
        "bursátil. Las estimaciones de riesgo pueden ser "
        "menos representativas."
    )


# ==========================================================
# 3. PRECIOS NORMALIZADOS
# ==========================================================

normalizados = precios / precios.iloc[0] * 100

crecimiento = (
    precios.iloc[-1] / precios.iloc[0] - 1
)


# ==========================================================
# 4. RENDIMIENTOS Y VALOR DE LA INVERSION
# ==========================================================

rend_simple = precios.pct_change().dropna()

rendimientos = np.log1p(
    rend_simple[activos]
)

rend_port_simple = (
    rend_simple[activos] * pesos
).sum(axis=1)

rend_port = np.log1p(rend_port_simple)

rend_port.name = "Portafolio"

rend_bench = np.log1p(
    rend_simple[benchmark]
)

rend_todos = rendimientos.copy()

rend_todos["Portafolio"] = rend_port

rend_todos[benchmark] = rend_bench

valor_port = capital * np.exp(
    rend_port.cumsum()
)

valor_bench = capital * np.exp(
    rend_bench.cumsum()
)

valor_port.loc[precios.index[0]] = capital

valor_bench.loc[precios.index[0]] = capital

valor_port = valor_port.sort_index()

valor_bench = valor_bench.sort_index()

rentabilidad_port = (
    valor_port.iloc[-1] / capital - 1
)

rentabilidad_bench = (
    valor_bench.iloc[-1] / capital - 1
)

ganancia = valor_port.iloc[-1] - capital

diferencia_benchmark = (
    rentabilidad_port - rentabilidad_bench
)


# ==========================================================
# 5. ESTADISTICAS DESCRIPTIVAS
# ==========================================================

resumen = pd.DataFrame({

    "Media diaria":
        rend_todos.mean(),

    "Mediana":
        rend_todos.median(),

    "Desv. estándar diaria":
        rend_todos.std(),

    "Mínimo":
        rend_todos.min(),

    "Máximo":
        rend_todos.max(),

    "Rendimiento anualizado":
        rend_todos.mean() * DIAS_ANIO,

    "Volatilidad anualizada":
        rend_todos.std() * np.sqrt(DIAS_ANIO)

})

vol_port = rend_port.std() * np.sqrt(DIAS_ANIO)

vol_bench = rend_bench.std() * np.sqrt(DIAS_ANIO)

rend_anual_port = rend_port.mean() * DIAS_ANIO


# ==========================================================
# 6. CORRELACION Y DIVERSIFICACION
# ==========================================================

correlacion = rendimientos.corr()

corr_sin_diag = correlacion.where(
    ~np.eye(len(activos), dtype=bool)
)

corr_promedio = correlacion.values[
    np.triu_indices(len(activos), k=1)
].mean()

pares_validos = corr_sin_diag.stack().dropna()

if not pares_validos.empty:

    a1, a2 = pares_validos.idxmax()

    activo_div = corr_sin_diag.mean().idxmin()

else:

    a1, a2 = activos[0], activos[1]

    activo_div = "No disponible"

vol_activos = (
    rendimientos.std() * np.sqrt(DIAS_ANIO)
)

vol_sin_div = (vol_activos * pesos).sum()

beneficio_div = vol_sin_div - vol_port

reduccion_relativa = (
    beneficio_div / vol_sin_div
    if vol_sin_div > 0 else np.nan
)


# ==========================================================
# 7. PROBABILIDADES EMPIRICAS
# ==========================================================

prob_perdida = (rend_port <= -0.02).mean()

prob_ganancia = (rend_port > 0.02).mean()

q05_emp = rend_port.quantile(0.05)

q01_emp = rend_port.quantile(0.01)

intervalo_emp = (
    rend_port.quantile(0.025),
    rend_port.quantile(0.975)
)


# ==========================================================
# 8. DISTRIBUCION NORMAL
# ==========================================================

mu_p = rend_port.mean()

sigma_p = rend_port.std()

umbrales = [-0.01, -0.02, -0.03, -0.04]

tabla_prob = pd.DataFrame({

    "Umbral": umbrales,

    "Probabilidad normal": [
        norm.cdf(u, mu_p, sigma_p)
        if sigma_p > 0 else np.nan
        for u in umbrales
    ],

    "Probabilidad empírica": [
        (rend_port <= u).mean()
        for u in umbrales
    ]

})

tabla_prob["Empírica / Normal"] = (
    tabla_prob["Probabilidad empírica"] /
    tabla_prob["Probabilidad normal"].replace(0, np.nan)
)

niveles_cuantiles = [0.01, 0.025, 0.05]

tabla_cuantiles = pd.DataFrame({

    "Nivel": niveles_cuantiles,

    "Cuantil normal": [
        norm.ppf(n, mu_p, sigma_p)
        if sigma_p > 0 else np.nan
        for n in niveles_cuantiles
    ],

    "Cuantil empírico": [
        rend_port.quantile(n)
        for n in niveles_cuantiles
    ]

})

asimetria = stats.skew(rend_port)

curtosis = stats.kurtosis(
    rend_port,
    fisher=True
)

jb = stats.jarque_bera(rend_port)


# ==========================================================
# 9. VALOR EN RIESGO - VaR
# ==========================================================

valor_actual = valor_port.iloc[-1]

filas_var = []

for confianza in [0.95, 0.99]:

    q_hist = rend_port.quantile(
        1 - confianza
    )

    q_normal = (
        norm.ppf(
            1 - confianza,
            mu_p,
            sigma_p
        )
        if sigma_p > 0 else np.nan
    )

    filas_var.append({

        "Confianza": f"{confianza:.0%}",

        "Cuantil normal": q_normal,

        "Cuantil histórico": q_hist,

        "VaR normal (USD)":
            valor_actual * (1 - np.exp(q_normal)),

        "VaR histórico (USD)":
            valor_actual * (1 - np.exp(q_hist))

    })

tabla_var = pd.DataFrame(
    filas_var
).set_index("Confianza")

var95 = tabla_var.loc[
    "95%", "VaR histórico (USD)"
]

var99 = tabla_var.loc[
    "99%", "VaR histórico (USD)"
]


# ==========================================================
# 10. TASA LIBRE DE RIESGO - FRED
# ==========================================================

@st.cache_data(ttl=3600, show_spinner=False)
def obtener_tasa_fred(fecha_corte):

    url = (
        "https://fred.stlouisfed.org/graph/"
        "fredgraph.csv?id=DGS3MO"
    )

    with urlopen(url, timeout=8) as respuesta:

        datos_fred = pd.read_csv(
            BytesIO(respuesta.read()),
            index_col=0,
            parse_dates=True
        )

    tasas = pd.to_numeric(
        datos_fred["DGS3MO"],
        errors="coerce"
    ).dropna()

    tasas = tasas.loc[:fecha_corte]

    if tasas.empty:
        raise ValueError("No hay tasas disponibles.")

    return (
        tasas.iloc[-1] / 100,
        tasas.index[-1].date()
    )


fecha_corte = pd.Timestamp(
    precios.index[-1]
).tz_localize(None)

st.sidebar.divider()

st.sidebar.subheader("Tasa libre de riesgo")

try:

    tasa_rf, fecha_rf = obtener_tasa_fred(
        fecha_corte
    )

    fuente_rf = f"FRED - {fecha_rf}"

    st.sidebar.metric(
        "Tasa anual",
        f"{tasa_rf:.2%}"
    )

    st.sidebar.caption(fuente_rf)

except Exception:

    st.sidebar.warning(
        "No fue posible consultar FRED automáticamente."
    )

    usar_manual = st.sidebar.checkbox(
        "Introducir tasa manualmente"
    )

    if usar_manual:

        tasa_rf = st.sidebar.number_input(
            "Tasa anual (%)",
            min_value=0.0,
            max_value=30.0,
            value=4.34,
            step=0.01
        ) / 100

        fuente_rf = "Tasa introducida manualmente"

        st.sidebar.caption(
            "4,34% es la referencia registrada en Colab "
            "para el 25 de noviembre de 2026. "
            "Verifica que corresponda al período seleccionado."
        )

    else:

        tasa_rf = np.nan

        fuente_rf = "No disponible"


# ==========================================================
# 11. DRAWDOWN Y RECUPERACION
# ==========================================================

dd_port = (
    valor_port / valor_port.cummax() - 1
)

dd_bench = (
    valor_bench / valor_bench.cummax() - 1
)

max_caida = dd_port.min()

fecha_caida = dd_port.idxmin()

fecha_pico = valor_port.loc[
    :fecha_caida
].idxmax()

valor_pico = valor_port.loc[fecha_pico]

posteriores = valor_port.loc[fecha_caida:]

recuperacion = posteriores[
    posteriores >= valor_pico
]

if not recuperacion.empty:

    fecha_recuperacion = recuperacion.index[0]

    dias_recuperacion = (
        fecha_recuperacion - fecha_caida
    ).days

    texto_recuperacion = (
        f"{dias_recuperacion} días"
    )

else:

    fecha_recuperacion = None

    texto_recuperacion = "Pendiente"


# ==========================================================
# 12. FICHA TECNICA
# ==========================================================

def ficha(r, valor):

    mu_a = r.mean() * DIAS_ANIO

    sigma_a = r.std() * np.sqrt(DIAS_ANIO)

    sharpe = (
        (mu_a - tasa_rf) / sigma_a
        if sigma_a > 0 and pd.notna(tasa_rf)
        else np.nan
    )

    return {

        "Rendimiento total":
            valor.iloc[-1] / valor.iloc[0] - 1,

        "Rendimiento anualizado":
            mu_a,

        "Volatilidad anualizada":
            sigma_a,

        "Sharpe":
            sharpe,

        "Máxima caída":
            (valor / valor.cummax() - 1).min(),

        "VaR 95% diario (histórico)":
            r.quantile(0.05),

        "Peor día":
            r.min(),

        "Mejor día":
            r.max(),

        "Asimetría":
            stats.skew(r),

        "Exceso de curtosis":
            stats.kurtosis(r, fisher=True)

    }


ficha_tecnica = pd.DataFrame({

    "Portafolio":
        ficha(rend_port, valor_port),

    benchmark:
        ficha(rend_bench, valor_bench)

})

sharpe_port = ficha_tecnica.loc[
    "Sharpe", "Portafolio"
]

sharpe_bench = ficha_tecnica.loc[
    "Sharpe", benchmark
]

def formato_numero(valor):

    if pd.isna(valor):
        return "No disponible"

    return f"{valor:.2f}"


ficha_visual = ficha_tecnica.copy().astype(object)

for indicador in ficha_tecnica.index:

    for columna in ficha_tecnica.columns:

        v = ficha_tecnica.loc[indicador, columna]

        if pd.isna(v):

            texto = "No disponible"

        elif indicador in [
            "Sharpe",
            "Asimetría",
            "Exceso de curtosis"
        ]:

            texto = f"{v:.2f}"

        else:

            texto = f"{v:.2%}"

        ficha_visual.loc[indicador, columna] = texto


# ==========================================================
# FUNCION PARA GRAFICAS
# ==========================================================

def mostrar_grafica(fig, key):

    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0B1220",
        plot_bgcolor="#0B1220",
        font=dict(
            color="#F1F5F9"
        ),
        margin=dict(
            l=35, r=25, t=55, b=35
        ),
        legend_title_text=""
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key=key
    )


# ==========================================================
# INDICADORES PRINCIPALES DEL DASHBOARD
# ==========================================================

st.header("Indicadores financieros")

st.caption(
    f"Período analizado: {precios.index[0].date()} "
    f"al {precios.index[-1].date()} | "
    f"{len(rend_port)} observaciones de rendimientos"
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Capital inicial",
    f"USD {capital:,.2f}"
)

c2.metric(
    "Capital final",
    f"USD {valor_actual:,.2f}"
)

c3.metric(
    "Ganancia o pérdida",
    f"USD {ganancia:,.2f}"
)

c4, c5, c6 = st.columns(3)

c4.metric(
    "Rentabilidad acumulada",
    f"{rentabilidad_port:.2%}",
    f"{diferencia_benchmark*100:.2f} pp vs SPY"
)

c5.metric(
    "Volatilidad anualizada",
    f"{vol_port:.2%}"
)

c6.metric(
    "Ratio Sharpe",
    formato_numero(sharpe_port)
)

st.divider()


# ==========================================================
# PESTANAS DEL DASHBOARD
# ==========================================================

t1, t2, t3, t4, t5, t6 = st.tabs([

    "Resumen general",

    "Activos",

    "Rentabilidad",

    "Diversificación",

    "Riesgo financiero",

    "Conclusiones"

])


# ==========================================================
# PESTANA 1 - RESUMEN GENERAL
# ==========================================================

with t1:

    st.header("Resumen general del portafolio")

    st.write(
        "Global Growth Portfolio está conformado por "
        "tres empresas de gran capitalización de Estados "
        "Unidos, pertenecientes a los sectores de tecnología "
        "y comunicaciones. Cada activo tiene una "
        "ponderación equivalente a un tercio del capital."
    )

    izquierda, derecha = st.columns([1, 2])

    with izquierda:

        st.subheader("Composición")

        fig = px.pie(

            names=activos,

            values=pesos.values,

            hole=0.55,

            color=activos,

            color_discrete_map=colores

        )

        fig.update_traces(
            textinfo="label+percent"
        )

        mostrar_grafica(
            fig, "composicion"
        )

    with derecha:

        st.subheader("Evolución de la inversión")

        valores = pd.DataFrame({

            "Portafolio": valor_port,

            benchmark: valor_bench

        })

        fig = px.line(

            valores,

            color_discrete_map=colores,

            labels={
                "value": "Valor (USD)",
                "index": "Fecha",
                "variable": "Serie"
            }

        )

        fig.add_hline(
            y=capital,
            line_dash="dot",
            line_color=GRIS
        )

        mostrar_grafica(
            fig, "evolucion_inversion"
        )

    st.divider()

    st.subheader("Ficha técnica comparativa")

    st.dataframe(
        ficha_visual,
        use_container_width=True
    )

    st.caption(
        f"Tasa libre de riesgo: "
        f"{tasa_rf:.2%} | {fuente_rf}"
        if pd.notna(tasa_rf)
        else "Sharpe no disponible sin tasa libre de riesgo."
    )

    st.caption(
        "El rendimiento anualizado corresponde a la media "
        "de los rendimientos logarítmicos diarios multiplicada "
        "por 252. El Sharpe sigue la metodología del taller."
    )

    st.download_button(

        "Descargar ficha técnica (CSV)",

        data=ficha_visual.to_csv().encode("utf-8-sig"),

        file_name="ficha_tecnica_portafolio.csv",

        mime="text/csv"

    )

    st.subheader("¿Por qué SPY?")

    st.write(
        "SPY fue seleccionado como benchmark porque busca "
        "replicar el comportamiento del índice S&P 500, "
        "permitiendo comparar el desempeño del portafolio "
        "con una referencia ampliamente utilizada del "
        "mercado accionario estadounidense."
    )


# ==========================================================
# PESTANA 2 - ACTIVOS
# ==========================================================

with t2:

    st.header("Análisis de los activos")

    empresas = pd.DataFrame({

        "Ticker": activos,

        "Empresa": [
            info_activos[a][0]
            for a in activos
        ],

        "Sector": [
            info_activos[a][1]
            for a in activos
        ],

        "Ponderación": [
            f"{pesos[a]:.2%}"
            for a in activos
        ],

        "Rentabilidad acumulada": [
            f"{crecimiento[a]:.2%}"
            for a in activos
        ]

    })

    st.dataframe(
        empresas,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Diagnóstico de los datos")

    a, b, c = st.columns(3)

    a.metric(
        "Días de precios disponibles",
        len(precios)
    )

    b.metric(
        "Series analizadas",
        len(precios.columns)
    )

    c.metric(
        "Filas descartadas",
        filas_originales - len(precios)
    )

    with st.expander("Consultar valores faltantes"):

        st.dataframe(
            faltantes.rename("Datos faltantes")
        )

    seleccion = st.multiselect(

        "Selecciona los activos para comparar",

        activos,

        default=activos

    )

    if seleccion:

        st.subheader("Precios normalizados")

        fig = px.line(

            normalizados[seleccion + [benchmark]],

            color_discrete_map=colores,

            labels={
                "value": "Índice base 100",
                "index": "Fecha",
                "variable": "Activo"
            }

        )

        mostrar_grafica(
            fig, "precios_normalizados"
        )

    st.divider()

    st.subheader("Rendimientos diarios")

    serie_elegida = st.selectbox(

        "Selecciona una serie",

        rend_todos.columns.tolist(),

        key="serie_diaria"

    )

    fig = px.line(

        rend_todos[serie_elegida],

        labels={
            "value": "Rendimiento logarítmico",
            "index": "Fecha"
        },

        color_discrete_sequence=[
            colores.get(serie_elegida, AZUL)
        ]

    )

    fig.update_yaxes(
        tickformat=".1%"
    )

    fig.add_hline(
        y=0,
        line_color=GRIS
    )

    mostrar_grafica(
        fig, "rendimientos_diarios"
    )

    st.subheader("Distribución de rendimientos")

    fig = px.histogram(

        rend_todos[serie_elegida],

        nbins=50,

        color_discrete_sequence=[
            colores.get(serie_elegida, AZUL)
        ],

        labels={
            "value": "Rendimiento logarítmico diario"
        }

    )

    fig.update_xaxes(
        tickformat=".1%"
    )

    mostrar_grafica(
        fig, "histograma_activo"
    )

    st.subheader("Diagrama de cajas")

    fig = px.box(

        rend_todos,

        color="variable",

        color_discrete_map=colores,

        labels={
            "value": "Rendimiento diario",
            "variable": "Serie"
        }

    )

    fig.update_yaxes(
        tickformat=".1%"
    )

    mostrar_grafica(
        fig, "boxplot"
    )

    st.subheader("Estadísticas descriptivas")

    st.dataframe(

        resumen.style.format("{:.2%}"),

        use_container_width=True

    )

    with st.expander("Consultar precios históricos"):

        st.dataframe(
            precios.round(2),
            use_container_width=True
        )

    st.download_button(

        "Descargar precios históricos",

        data=precios.to_csv().encode("utf-8-sig"),

        file_name="precios_historicos.csv",

        mime="text/csv"

    )


# ==========================================================
# PESTANA 3 - RENTABILIDAD
# ==========================================================

with t3:

    st.header("Análisis de rentabilidad")

    r1, r2, r3 = st.columns(3)

    r1.metric(
        "Rentabilidad del portafolio",
        f"{rentabilidad_port:.2%}"
    )

    r2.metric(
        "Rentabilidad del benchmark",
        f"{rentabilidad_bench:.2%}"
    )

    r3.metric(
        "Diferencia frente al benchmark",
        f"{diferencia_benchmark*100:.2f} pp"
    )

    st.subheader("Rentabilidad acumulada por activo")

    crecimiento_total = crecimiento.copy()

    crecimiento_total["Portafolio"] = (
        rentabilidad_port
    )

    crecimiento_total = crecimiento_total.sort_values(
        ascending=False
    )

    tabla_crecimiento = pd.DataFrame({

        "Activo": crecimiento_total.index,

        "Rentabilidad": crecimiento_total.values

    })

    fig = px.bar(

        tabla_crecimiento,

        x="Activo",

        y="Rentabilidad",

        color="Activo",

        color_discrete_map=colores,

        text="Rentabilidad"

    )

    fig.update_traces(
        texttemplate="%{text:.2%}",
        textposition="outside"
    )

    fig.update_yaxes(
        tickformat=".0%"
    )

    mostrar_grafica(
        fig, "rentabilidad_activos"
    )

    mejor_activo = crecimiento[activos].idxmax()

    peor_activo = crecimiento[activos].idxmin()

    activos_superiores = (
        crecimiento[activos] > crecimiento[benchmark]
    ).sum()

    st.write(
        f"**Activo con mayor crecimiento:** "
        f"{mejor_activo}, "
        f"con {crecimiento[mejor_activo]:.2%}."
    )

    st.write(
        f"**Activo con menor crecimiento:** "
        f"{peor_activo}, "
        f"con {crecimiento[peor_activo]:.2%}."
    )

    st.write(
        f"**Activos que superaron a SPY:** "
        f"{activos_superiores} de {len(activos)}."
    )

    st.subheader("Mapa riesgo-rendimiento")

    mapa = resumen.reset_index().rename(
        columns={"index": "Serie"}
    )

    fig = px.scatter(

        mapa,

        x="Volatilidad anualizada",

        y="Rendimiento anualizado",

        color="Serie",

        text="Serie",

        color_discrete_map=colores

    )

    fig.update_traces(
        marker=dict(size=15),
        textposition="top center"
    )

    fig.update_xaxes(
        tickformat=".1%"
    )

    fig.update_yaxes(
        tickformat=".1%"
    )

    fig.add_hline(
        y=0,
        line_dash="dot"
    )

    mostrar_grafica(
        fig, "mapa_riesgo"
    )

    st.caption(
        "El gráfico permite identificar la relación "
        "entre el rendimiento anualizado y el riesgo "
        "medido mediante la volatilidad."
    )


# ==========================================================
# PESTANA 4 - DIVERSIFICACION
# ==========================================================

with t4:

    st.header("Correlación y diversificación")

    d1, d2, d3 = st.columns(3)

    d1.metric(

        "Volatilidad sin diversificar",

        f"{vol_sin_div:.2%}"

    )

    d2.metric(

        "Volatilidad del portafolio",

        f"{vol_port:.2%}"

    )

    d3.metric(

        "Reducción del riesgo",

        f"{beneficio_div*100:.2f} pp"

    )

    st.metric(

        "Reducción relativa de la volatilidad",

        f"{reduccion_relativa:.2%}"

    )

    izquierda, derecha = st.columns(2)

    with izquierda:

        st.subheader("Matriz de correlación")

        fig = px.imshow(

            correlacion,

            text_auto=".2f",

            color_continuous_scale="RdBu_r",

            zmin=-1,

            zmax=1

        )

        mostrar_grafica(
            fig, "matriz_correlacion"
        )

    with derecha:

        st.subheader("Beneficio de diversificar")

        tabla_div = pd.DataFrame({

            "Escenario": [
                "Sin diversificación",
                "Portafolio"
            ],

            "Volatilidad": [
                vol_sin_div,
                vol_port
            ]

        })

        fig = px.bar(

            tabla_div,

            x="Volatilidad",

            y="Escenario",

            color="Escenario",

            orientation="h",

            text="Volatilidad",

            color_discrete_sequence=[
                GRIS, VERDE
            ]

        )

        fig.update_traces(
            texttemplate="%{text:.2%}"
        )

        fig.update_xaxes(
            tickformat=".0%"
        )

        mostrar_grafica(
            fig, "beneficio_div"
        )

    st.write(
        f"**Correlación promedio:** "
        f"{corr_promedio:.2f}"
    )

    st.write(
        f"**Pareja más correlacionada:** "
        f"{a1} y {a2}."
    )

    st.write(
        f"**Activo con menor correlación promedio:** "
        f"{activo_div}."
    )

    st.subheader("Relación entre activos")

    fig = px.scatter(

        rendimientos,

        x=a1,

        y=a2,

        opacity=0.55,

        color_discrete_sequence=[AZUL],

        title=f"{a1} frente a {a2}"

    )

    fig.update_xaxes(
        tickformat=".1%"
    )

    fig.update_yaxes(
        tickformat=".1%"
    )

    fig.add_hline(
        y=0,
        line_color=GRIS
    )

    fig.add_vline(
        x=0,
        line_color=GRIS
    )

    mostrar_grafica(
        fig, "dispersion_correlacion"
    )

    st.info(
        "El escenario sin diversificación supone una "
        "correlación positiva perfecta entre los activos. "
        "La comparación permite estimar el beneficio "
        "de combinar inversiones con comportamientos "
        "diferentes."
    )


# ==========================================================
# PESTANA 5 - RIESGO FINANCIERO
# ==========================================================

with t5:

    st.header("Análisis del riesgo financiero")

    riesgo1, riesgo2, riesgo3, riesgo4 = st.tabs([

        "Probabilidades",

        "Distribución normal",

        "Valor en Riesgo (VaR)",

        "Drawdown"

    ])


    # ------------------------------------------------------
    # PROBABILIDADES
    # ------------------------------------------------------

    with riesgo1:

        st.subheader("Probabilidades empíricas")

        p1, p2 = st.columns(2)

        p1.metric(

            "Probabilidad de rendimiento log. ≤ -2%",

            f"{prob_perdida:.2%}"

        )

        p2.metric(

            "Probabilidad de rendimiento log. > 2%",

            f"{prob_ganancia:.2%}"

        )

        st.write(
            f"Frecuencia anual estimada de rendimientos "
            f"inferiores o iguales a -2%: "
            f"{prob_perdida*DIAS_ANIO:.0f} días."
        )

        st.write(
            f"Frecuencia anual estimada de rendimientos "
            f"superiores a 2%: "
            f"{prob_ganancia*DIAS_ANIO:.0f} días."
        )

        st.write(
            f"Cuantil histórico del 5%: {q05_emp:.2%}"
        )

        st.write(
            f"Cuantil histórico del 1%: {q01_emp:.2%}"
        )

        st.write(
            f"Intervalo empírico central del 95%: "
            f"[{intervalo_emp[0]:.2%}, "
            f"{intervalo_emp[1]:.2%}]"
        )

        st.subheader(
            "Probabilidad normal frente a empírica"
        )

        st.dataframe(

            tabla_prob.style.format({

                "Umbral": "{:.0%}",

                "Probabilidad normal": "{:.2%}",

                "Probabilidad empírica": "{:.2%}",

                "Empírica / Normal": "{:.2f}"

            }),

            hide_index=True,

            use_container_width=True

        )

        datos_prob = tabla_prob.copy()

        datos_prob["Umbral"] = (
            datos_prob["Umbral"].map(
                lambda x: f"{x:.0%}"
            )
        )

        fig = px.bar(

            datos_prob,

            x="Umbral",

            y=[
                "Probabilidad normal",
                "Probabilidad empírica"
            ],

            barmode="group",

            color_discrete_sequence=[
                AZUL, VERDE
            ]

        )

        fig.update_yaxes(
            tickformat=".1%"
        )

        mostrar_grafica(
            fig, "probabilidades"
        )

        st.subheader("Cuantiles comparativos")

        st.dataframe(

            tabla_cuantiles.style.format("{:.2%}"),

            hide_index=True,

            use_container_width=True

        )


    # ------------------------------------------------------
    # DISTRIBUCION NORMAL
    # ------------------------------------------------------

    with riesgo2:

        st.subheader(
            "Distribución de los rendimientos del portafolio"
        )

        n1, n2, n3 = st.columns(3)

        n1.metric(
            "Media diaria",
            f"{mu_p:.3%}"
        )

        n2.metric(
            "Desviación estándar",
            f"{sigma_p:.3%}"
        )

        n3.metric(
            "Asimetría",
            formato_numero(asimetria)
        )

        fig = go.Figure()

        fig.add_trace(

            go.Histogram(

                x=rend_port,

                histnorm="probability density",

                name="Rendimientos históricos",

                opacity=0.65,

                marker_color=AZUL

            )

        )

        if sigma_p > 0:

            x = np.linspace(

                min(rend_port.min(), mu_p-4*sigma_p),

                max(rend_port.max(), mu_p+4*sigma_p),

                500

            )

            fig.add_trace(

                go.Scatter(

                    x=x,

                    y=norm.pdf(
                        x, mu_p, sigma_p
                    ),

                    mode="lines",

                    name="Distribución normal",

                    line=dict(
                        color=ROJO,
                        width=3
                    )

                )

            )

        fig.add_vline(

            x=q05_emp,

            line_color=VERDE,

            line_dash="dash"

        )

        fig.update_layout(

            xaxis_title="Rendimiento logarítmico diario",

            yaxis_title="Densidad"

        )

        fig.update_xaxes(
            tickformat=".1%"
        )

        mostrar_grafica(
            fig, "distribucion_normal"
        )

        st.subheader("Prueba de normalidad")

        n4, n5, n6 = st.columns(3)

        n4.metric(

            "Exceso de curtosis",

            formato_numero(curtosis)

        )

        n5.metric(

            "Jarque-Bera",

            formato_numero(jb.statistic)

        )

        n6.metric(

            "P-valor",

            f"{jb.pvalue:.4g}"

        )

        if pd.isna(jb.pvalue):

            st.info(
                "No es posible evaluar la normalidad "
                "con los datos seleccionados."
            )

        elif jb.pvalue < 0.05:

            st.warning(
                "Se rechaza la hipótesis de normalidad "
                "al nivel de significancia del 5%."
            )

        else:

            st.info(
                "No se rechaza la hipótesis de normalidad "
                "al nivel de significancia del 5%."
            )

        st.subheader("Gráfico Q-Q")

        if sigma_p > 0:

            (teoricos, observados), ajuste = (
                stats.probplot(
                    rend_port,
                    dist="norm"
                )
            )

            pendiente, intercepto, _ = ajuste

            fig = go.Figure()

            fig.add_trace(

                go.Scatter(

                    x=teoricos,

                    y=observados,

                    mode="markers",

                    name="Rendimientos observados",

                    marker=dict(
                        color=AZUL
                    )

                )

            )

            fig.add_trace(

                go.Scatter(

                    x=teoricos,

                    y=pendiente*teoricos + intercepto,

                    mode="lines",

                    name="Referencia normal",

                    line=dict(
                        color=ROJO
                    )

                )

            )

            fig.update_layout(

                xaxis_title="Cuantiles teóricos",

                yaxis_title="Cuantiles observados"

            )

            mostrar_grafica(
                fig, "grafico_qq"
            )

        st.caption(
            "Las desviaciones de los puntos respecto "
            "a la línea de referencia permiten identificar "
            "diferencias frente a una distribución normal."
        )


    # ------------------------------------------------------
    # VALOR EN RIESGO
    # ------------------------------------------------------

    with riesgo3:

        st.subheader(
            "Valor en Riesgo diario del portafolio"
        )

        v1, v2 = st.columns(2)

        v1.metric(

            "VaR histórico 95%",

            f"USD {var95:,.2f}"

        )

        v2.metric(

            "VaR histórico 99%",

            f"USD {var99:,.2f}"

        )

        st.dataframe(

            tabla_var.style.format({

                "Cuantil normal": "{:.2%}",

                "Cuantil histórico": "{:.2%}",

                "VaR normal (USD)": "${:,.2f}",

                "VaR histórico (USD)": "${:,.2f}"

            }),

            use_container_width=True

        )

        nivel = st.selectbox(

            "Nivel de confianza",

            ["95%", "99%"]

        )

        var_seleccionado = tabla_var.loc[
            nivel,
            "VaR histórico (USD)"
        ]

        var_normal_seleccionado = tabla_var.loc[
            nivel,
            "VaR normal (USD)"
        ]

        col1, col2 = st.columns(2)

        col1.metric(

            "VaR histórico",

            f"USD {var_seleccionado:,.2f}"

        )

        col2.metric(

            "VaR normal",

            f"USD {var_normal_seleccionado:,.2f}"

        )

        datos_var = tabla_var.reset_index()

        fig = px.bar(

            datos_var,

            x="Confianza",

            y=[
                "VaR normal (USD)",
                "VaR histórico (USD)"
            ],

            barmode="group",

            color_discrete_sequence=[
                AZUL, VERDE
            ]

        )

        fig.update_yaxes(
            title="Valor en riesgo (USD)"
        )

        mostrar_grafica(
            fig, "comparacion_var"
        )

        st.write(
            f"Con un nivel de confianza del {nivel}, "
            f"el VaR histórico diario estima un umbral "
            f"de pérdida de USD "
            f"{var_seleccionado:,.2f}, considerando "
            f"un valor actual del portafolio de "
            f"USD {valor_actual:,.2f}."
        )

        st.warning(
            "El VaR no representa una pérdida máxima "
            "garantizada. Las pérdidas pueden superar "
            "este umbral."
        )


    # ------------------------------------------------------
    # DRAWDOWN
    # ------------------------------------------------------

    with riesgo4:

        st.subheader(
            "Máxima caída y recuperación"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(

            "Máxima caída del portafolio",

            f"{max_caida:.2%}"

        )

        c2.metric(

            "Máxima caída de SPY",

            f"{dd_bench.min():.2%}"

        )

        c3.metric(

            "Tiempo de recuperación",

            texto_recuperacion

        )

        fig = go.Figure()

        fig.add_trace(

            go.Scatter(

                x=dd_port.index,

                y=dd_port,

                name="Portafolio",

                fill="tozeroy",

                line=dict(
                    color=ROJO
                )

            )

        )

        fig.add_trace(

            go.Scatter(

                x=dd_bench.index,

                y=dd_bench,

                name=benchmark,

                line=dict(
                    color=GRIS,
                    dash="dash"
                )

            )

        )

        fig.update_yaxes(

            tickformat=".0%",

            title="Drawdown"

        )

        mostrar_grafica(
            fig, "drawdown"
        )

        st.write(

            f"**Fecha del máximo previo:** "
            f"{fecha_pico.date()}"

        )

        st.write(

            f"**Fecha de máxima caída:** "
            f"{fecha_caida.date()}"

        )

        if fecha_recuperacion is not None:

            st.write(

                f"**Fecha de recuperación:** "
                f"{fecha_recuperacion.date()}"

            )

            st.write(
                f"El portafolio tardó "
                f"{dias_recuperacion} días calendario "
                f"en recuperar su máximo anterior, "
                f"contados desde el punto mínimo."
            )

        else:

            st.write(
                "El portafolio todavía no había "
                "recuperado su máximo previo al "
                "finalizar el período analizado."
            )


# ==========================================================
# PESTANA 6 - CONCLUSIONES
# ==========================================================

with t6:

    st.header("Resumen para inversionistas")

    st.subheader("Resumen ejecutivo")

    st.write(
        f"Global Growth Portfolio es un portafolio "
        f"conformado por Apple, Microsoft y Alphabet, "
        f"con ponderaciones iguales. Durante el período "
        f"analizado obtuvo una rentabilidad acumulada "
        f"del {rentabilidad_port:.2%}, frente al "
        f"{rentabilidad_bench:.2%} del benchmark SPY. "
        f"La inversión inicial de USD {capital:,.2f} "
        f"se habría convertido en USD {valor_actual:,.2f}."
    )

    st.subheader("Hallazgos principales")

    st.markdown(f"""
**1. Rendimiento**

El portafolio presentó una diferencia de
{diferencia_benchmark*100:.2f} puntos porcentuales
frente al benchmark.

**2. Diversificación**

La combinación de los tres activos presentó una
reducción de la volatilidad de
{beneficio_div*100:.2f} puntos porcentuales frente
al escenario de correlación positiva perfecta.

**3. Riesgo financiero**

La volatilidad anualizada del portafolio fue del
{vol_port:.2%}, con una máxima caída del
{abs(max_caida):.2%} y un VaR histórico diario
al 95% de USD {var95:,.2f}.
""")

    st.subheader("Rendimiento ajustado por riesgo")

    s1, s2 = st.columns(2)

    s1.metric(

        "Sharpe del portafolio",

        formato_numero(sharpe_port)

    )

    s2.metric(

        "Sharpe del benchmark",

        formato_numero(sharpe_bench)

    )

    if pd.notna(sharpe_port) and pd.notna(sharpe_bench):

        if sharpe_port > sharpe_bench:

            st.write(
                "El portafolio presentó un Sharpe "
                "superior al benchmark durante el "
                "período analizado."
            )

        elif sharpe_port < sharpe_bench:

            st.write(
                "El benchmark presentó un Sharpe "
                "superior al portafolio durante el "
                "período analizado."
            )

        else:

            st.write(
                "Ambas inversiones presentaron "
                "el mismo indicador Sharpe."
            )

    st.subheader("Principales riesgos")

    st.write(
        "El principal riesgo del portafolio se encuentra "
        "asociado a la concentración de la inversión en "
        "empresas pertenecientes a los sectores de "
        "tecnología y comunicaciones. Aunque existe "
        "diversificación entre las empresas seleccionadas, "
        "estas pueden verse afectadas simultáneamente por "
        "cambios en las condiciones económicas, tasas de "
        "interés y expectativas del mercado."
    )

    st.subheader("Perfil del inversionista")

    st.write(
        "Global Growth Portfolio está orientado "
        "principalmente hacia un inversionista con "
        "un perfil de riesgo agresivo, interesado "
        "en el crecimiento del capital y dispuesto "
        "a asumir fluctuaciones en el valor de su "
        "inversión."
    )

    st.subheader("Limitaciones del análisis")

    st.markdown("""
- Los resultados corresponden a un período histórico.
- Se supone un rebalanceo diario con ponderaciones iguales.
- No se incluyen impuestos ni costos de transacción.
- No se considera el riesgo cambiario entre USD y COP.
- El portafolio presenta concentración sectorial.
- La distribución normal puede subestimar eventos extremos.
- La tasa libre de riesgo utilizada es la disponible al cierre del período.
""")

    st.subheader("Fuentes de información")

    st.markdown("""
- [Yahoo Finance](https://finance.yahoo.com/)
- [Federal Reserve Economic Data — FRED](https://fred.stlouisfed.org/series/DGS3MO)
- Taller académico de análisis y presentación de portafolios.
""")

    st.warning(
        "Rendimientos pasados no garantizan rendimientos "
        "futuros. Este análisis tiene fines exclusivamente "
        "académicos y no constituye una recomendación "
        "de inversión."
    )


# ==========================================================
# VERIFICACION GENERAL
# ==========================================================

assert len(activos) == 3

assert np.isclose(pesos.sum(), 1)

assert not precios.isna().any().any()

assert not rend_port.isna().any()

assert not rend_bench.isna().any()

assert len(ficha_tecnica.columns) == 2


# ==========================================================
# PIE DE PAGINA
# ==========================================================

st.divider()

st.markdown(

    '<p style="text-align:center;color:#94A3B8;font-size:14px;">Global Growth Portfolio | Diana Marcela Naar Álvarez | Instituto Tecnológico Metropolitano | 2026</p>',

    unsafe_allow_html=True

)

st.caption(
    "Desarrollado con Python, Streamlit, Yahoo Finance, "
    "Pandas, NumPy, SciPy y Plotly."
)
