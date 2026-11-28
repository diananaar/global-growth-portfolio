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


# ==========================================
# CONFIGURACION GENERAL
# ==========================================

st.set_page_config(
    page_title="Global Growth Portfolio",
    page_icon="📈",
    layout="wide"
)

# PORTADA

st.caption("INSTITUTO TECNOLÓGICO METROPOLITANO — ITM")

st.title("📈 Global Growth Portfolio")

st.markdown("### Dashboard de análisis financiero")

st.markdown("**Presentado por:** Diana Marcela Naar Álvarez")
st.markdown("**Año:** 2026")

st.markdown("**Objetivo**")

st.write(
    "Analizar el comportamiento financiero de un portafolio "
    "de inversión conformado por Apple, Microsoft y Alphabet, "
    "mediante herramientas de programación, estadística y "
    "visualización interactiva, con el propósito de evaluar "
    "su rentabilidad, riesgo y diversificación frente al "
    "benchmark SPY."
)

st.divider()


# ==========================================
# PORTAFOLIO
# ==========================================

activos = ["AAPL", "MSFT", "GOOGL"]
benchmark = "SPY"

pesos = pd.Series([1/3]*3, index=activos)

colores = {
    "AAPL": "#4285F4",
    "MSFT": "#00B894",
    "GOOGL": "#F4B942",
    "Portafolio": "#38BDF8",
    "SPY": "#94A3B8"
}

hoy = pd.Timestamp.now(
    tz="America/New_York"
).date()

st.sidebar.header("Configuración del portafolio")

inicio = st.sidebar.date_input(
    "Fecha inicial",
    (pd.Timestamp(hoy) -
     pd.DateOffset(years=2, days=7)).date(),
    max_value=hoy
)

fin = st.sidebar.date_input(
    "Fecha final",
    hoy,
    max_value=hoy
)

capital = st.sidebar.number_input(
    "Capital inicial (USD)",
    min_value=100,
    value=10000,
    step=500
)

st.sidebar.markdown("### Activos seleccionados")

st.sidebar.write("🍎 Apple — AAPL")
st.sidebar.write("💻 Microsoft — MSFT")
st.sidebar.write("🌐 Alphabet — GOOGL")
st.sidebar.write("Benchmark: SPY")

st.sidebar.caption(
    "Ponderación: 33,33% por activo."
)


# ==========================================
# DESCARGA DE DATOS
# ==========================================

@st.cache_data(ttl=3600)
def descargar(inicio, fin):

    datos = yf.download(
        activos + [benchmark],
        start=inicio,
        end=pd.Timestamp(fin) + pd.Timedelta(days=1),
        auto_adjust=True,
        progress=False
    )

    precios = datos["Close"].reindex(
        columns=activos + [benchmark]
    ).dropna().sort_index()

    return precios[(precios > 0).all(axis=1)]


if inicio >= fin:
    st.error("Selecciona un período válido.")
    st.stop()

try:
    precios = descargar(inicio, fin)

except Exception:
    st.error("No fue posible descargar los datos.")
    st.stop()

if len(precios) < 5:
    st.warning("Selecciona un período más amplio.")
    st.stop()


# ==========================================
# RENDIMIENTOS
# ==========================================

simples = precios.pct_change().dropna()

rend = np.log1p(simples)

rend_port = np.log1p(
    (simples[activos] * pesos).sum(axis=1)
)

rend_bench = rend[benchmark]

valor_port = capital * np.exp(rend_port.cumsum())

valor_bench = capital * np.exp(rend_bench.cumsum())

valor_port.loc[precios.index[0]] = capital

valor_bench.loc[precios.index[0]] = capital

valor_port = valor_port.sort_index()
valor_bench = valor_bench.sort_index()

rentabilidad = valor_port.iloc[-1] / capital - 1

rent_bench = valor_bench.iloc[-1] / capital - 1

volatilidad = rend_port.std() * np.sqrt(252)

drawdown = valor_port / valor_port.cummax() - 1

dd_bench = valor_bench / valor_bench.cummax() - 1

mu = rend_port.mean()

sigma = rend_port.std()

q05 = rend_port.quantile(0.05)

q01 = rend_port.quantile(0.01)


# ==========================================
# TASA LIBRE DE RIESGO
# ==========================================

@st.cache_data(ttl=3600, show_spinner=False)
def descargar_tasa(fecha):

    url = (
        "https://fred.stlouisfed.org/graph/"
        "fredgraph.csv?id=DGS3MO"
    )

    with urlopen(url, timeout=8) as respuesta:

        datos = pd.read_csv(
            BytesIO(respuesta.read()),
            index_col=0,
            parse_dates=True
        )

    tasas = pd.to_numeric(
        datos["DGS3MO"],
        errors="coerce"
    ).dropna()

    tasas = tasas.loc[:fecha]

    return tasas.iloc[-1]/100, tasas.index[-1].date()


try:

    tasa_rf, fecha_rf = descargar_tasa(
        pd.Timestamp(precios.index[-1]).tz_localize(None)
    )

    fuente_rf = f"FRED — {fecha_rf}"

except Exception:

    tasa_rf = st.sidebar.number_input(
        "Tasa libre de riesgo anual (%)",
        min_value=0.0,
        max_value=30.0,
        value=4.34,
        step=0.01
    ) / 100

    fuente_rf = "Referencia manual"

    st.sidebar.caption(
        "Referencia de Colab: 4,34% al 25/11/2026. "
        "Ajustar si se selecciona otro período."
    )


# ==========================================
# FICHA TECNICA Y SHARPE
# ==========================================

def ficha(r, valor):

    rendimiento_anual = r.mean() * 252

    vol_anual = r.std() * np.sqrt(252)

    sharpe = (
        (rendimiento_anual - tasa_rf) / vol_anual
        if vol_anual > 0 else np.nan
    )

    return {

        "Rentabilidad acumulada":
            valor.iloc[-1] / valor.iloc[0] - 1,

        "Rendimiento log. anualizado":
            rendimiento_anual,

        "Volatilidad anualizada":
            vol_anual,

        "Ratio Sharpe":
            sharpe,

        "Máxima caída":
            (valor / valor.cummax() - 1).min(),

        "Cuantil histórico 5%":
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

    "Portafolio": ficha(rend_port, valor_port),

    "SPY": ficha(rend_bench, valor_bench)

})

ficha_visual = ficha_tecnica.copy().astype(object)

for indicador in ficha_tecnica.index:

    for columna in ficha_tecnica.columns:

        v = ficha_tecnica.loc[indicador, columna]

        if pd.isna(v):

            texto = "No disponible"

        elif indicador in [
            "Ratio Sharpe",
            "Asimetría",
            "Exceso de curtosis"
        ]:

            texto = f"{v:.2f}"

        else:

            texto = f"{v:.2%}"

        ficha_visual.loc[indicador, columna] = texto

sharpe_port = ficha_tecnica.loc[
    "Ratio Sharpe", "Portafolio"
]


# ==========================================
# VALOR EN RIESGO
# ==========================================

valor_actual = valor_port.iloc[-1]

var_tabla = pd.DataFrame({

    "Cuantil normal": [
        norm.ppf(0.05, mu, sigma) if sigma > 0 else np.nan,
        norm.ppf(0.01, mu, sigma) if sigma > 0 else np.nan
    ],

    "Cuantil histórico": [q05, q01]

}, index=["95%", "99%"])

var_tabla["VaR normal (USD)"] = (
    valor_actual *
    (1 - np.exp(var_tabla["Cuantil normal"]))
)

var_tabla["VaR histórico (USD)"] = (
    valor_actual *
    (1 - np.exp(var_tabla["Cuantil histórico"]))
)

var95 = var_tabla.loc["95%", "VaR histórico (USD)"]


# ==========================================
# DIVERSIFICACION
# ==========================================

vol_activos = rend[activos].std() * np.sqrt(252)

vol_sin_div = (vol_activos * pesos).sum()

beneficio_div = vol_sin_div - volatilidad


# ==========================================
# INDICADORES PRINCIPALES
# ==========================================

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Capital final",
    f"USD {valor_actual:,.2f}"
)

c2.metric(
    "Rentabilidad acumulada",
    f"{rentabilidad:.2%}",
    f"{(rentabilidad-rent_bench)*100:.2f} pp vs SPY"
)

c3.metric(
    "Volatilidad anual",
    f"{volatilidad:.2%}"
)

c4.metric(
    "Ratio Sharpe",
    f"{sharpe_port:.2f}" if pd.notna(sharpe_port)
    else "No disponible"
)

st.caption(
    f"Período analizado: {precios.index[0].date()} "
    f"al {precios.index[-1].date()}"
)


# ==========================================
# PESTANAS
# ==========================================

t1, t2, t3, t4, t5 = st.tabs([

    "Resumen general",
    "Activos",
    "Rentabilidad",
    "Riesgo financiero",
    "Conclusiones"

])


# ==========================================
# 1. RESUMEN GENERAL
# ==========================================

with t1:

    izquierda, derecha = st.columns([1, 2])

    with izquierda:

        st.subheader("Composición")

        fig = px.pie(
            names=activos,
            values=pesos.values,
            hole=0.55,
            color_discrete_sequence=[
                "#4285F4", "#00B894", "#F4B942"
            ]
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    with derecha:

        st.subheader("Evolución de la inversión")

        valores = pd.DataFrame({
            "Portafolio": valor_port,
            "SPY": valor_bench
        })

        fig = px.line(
            valores,
            color_discrete_map=colores,
            labels={
                "value": "USD",
                "variable": "Serie",
                "index": "Fecha"
            }
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    st.metric(
        "Ganancia o pérdida acumulada",
        f"USD {valor_actual-capital:,.2f}"
    )

    st.divider()

    st.subheader("Ficha técnica comparativa")

    st.dataframe(
        ficha_visual,
        use_container_width=True
    )

    st.caption(
        f"Tasa libre de riesgo: {tasa_rf:.2%} "
        f"| Fuente: {fuente_rf}"
    )

    st.caption(
        "Sharpe calculado según la metodología "
        "de rendimientos logarítmicos del taller."
    )


# ==========================================
# 2. ACTIVOS
# ==========================================

with t2:

    st.subheader("Comportamiento de los activos")

    seleccion = st.multiselect(
        "Selecciona los activos",
        activos,
        default=activos
    )

    if seleccion:

        normalizados = precios / precios.iloc[0] * 100

        fig = px.line(
            normalizados[seleccion + [benchmark]],
            title="Precios normalizados en base 100",
            color_discrete_map=colores
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

        # Boxplot corregido

        fig = go.Figure()

        for activo in seleccion:

            fig.add_trace(go.Box(
                y=rend[activo],
                name=activo,
                marker_color=colores[activo]
            ))

        fig.update_layout(
            title="Dispersión de los rendimientos diarios",
            yaxis_title="Rendimiento logarítmico"
        )

        fig.update_yaxes(tickformat=".1%")

        st.plotly_chart(
            fig, use_container_width=True
        )

    st.subheader("Últimos precios de cierre ajustados")

    st.dataframe(
        precios.tail(10).round(2),
        use_container_width=True
    )


# ==========================================
# 3. RENTABILIDAD
# ==========================================

with t3:

    st.subheader("Comparación de rentabilidad")

    crecimiento = precios.iloc[-1] / precios.iloc[0] - 1

    crecimiento["Portafolio"] = rentabilidad

    crecimiento = crecimiento.sort_values(
        ascending=False
    )

    fig = px.bar(
        x=crecimiento.index,
        y=crecimiento.values * 100,
        color=crecimiento.index,
        color_discrete_map=colores,
        labels={
            "x": "Activo",
            "y": "Rentabilidad (%)"
        }
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    todos = rend.copy()

    todos["Portafolio"] = rend_port

    resumen = pd.DataFrame({

        "Rendimiento logarítmico anualizado":
            todos.mean() * 252 * 100,

        "Volatilidad anualizada":
            todos.std() * np.sqrt(252) * 100

    })

    fig = px.scatter(
        resumen,
        x="Volatilidad anualizada",
        y="Rendimiento logarítmico anualizado",
        text=resumen.index,
        title="Mapa riesgo–rendimiento (%)"
    )

    fig.update_traces(
        textposition="top center",
        marker={"size": 14}
    )

    st.plotly_chart(
        fig, use_container_width=True
    )

    st.dataframe(
        resumen.round(2),
        use_container_width=True
    )


# ==========================================
# 4. RIESGO FINANCIERO
# ==========================================

with t4:

    st.subheader("Análisis del riesgo financiero")

    a, b, c = st.columns(3)

    a.metric(
        "VaR histórico 95%",
        f"USD {var95:,.2f}"
    )

    b.metric(
        "Prob. rendimiento log. ≤ -2%",
        f"{(rend_port <= -0.02).mean():.2%}"
    )

    c.metric(
        "Máxima caída",
        f"{drawdown.min():.2%}"
    )

    izquierda, derecha = st.columns(2)

    with izquierda:

        fig = px.imshow(
            rend[activos].corr(),
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            title="Matriz de correlación"
        )

        st.plotly_chart(
            fig, use_container_width=True
        )

    with derecha:

        fig = go.Figure()

        fig.add_trace(go.Histogram(
            x=rend_port,
            histnorm="probability density",
            name="Rendimientos históricos",
            opacity=0.65
        ))

        if sigma > 0:

            x = np.linspace(
                rend_port.min(),
                rend_port.max(),
                400
            )

            fig.add_trace(go.Scatter(
                x=x,
                y=norm.pdf(x, mu, sigma),
                name="Distribución normal",
                line=dict(color="red")
            ))

        fig.add_vline(
            x=q05,
            line_dash="dash",
            line_color="red"
        )

        fig.update_layout(
            title="Distribución normal y VaR"
        )

        fig.update_xaxes(tickformat=".1%")

        st.plotly_chart(
            fig, use_container_width=True
        )

    jb = stats.jarque_bera(rend_port)

    st.write(
        f"**Prueba Jarque-Bera:** "
        f"p-valor = {jb.pvalue:.4g}"
    )

    if pd.isna(jb.pvalue):
        st.info("No es posible evaluar la normalidad.")

    elif jb.pvalue < 0.05:
        st.write("Se rechaza la hipótesis de normalidad.")

    else:
        st.write("No se rechaza la hipótesis de normalidad.")

    st.divider()

    st.subheader("Valor en Riesgo — VaR")

    st.dataframe(
        var_tabla.style.format({
            "Cuantil normal": "{:.2%}",
            "Cuantil histórico": "{:.2%}",
            "VaR normal (USD)": "${:,.2f}",
            "VaR histórico (USD)": "${:,.2f}"
        }),
        use_container_width=True
    )

    st.caption(
        "El VaR estima un umbral de pérdida diaria, "
        "pero no garantiza una pérdida máxima."
    )

    st.divider()

    st.subheader("Beneficio de la diversificación")

    d1, d2, d3 = st.columns(3)

    d1.metric(
        "Volatilidad sin diversificación",
        f"{vol_sin_div:.2%}"
    )

    d2.metric(
        "Volatilidad del portafolio",
        f"{volatilidad:.2%}"
    )

    d3.metric(
        "Reducción de volatilidad",
        f"{beneficio_div*100:.2f} pp"
    )

    st.caption(
        "El escenario sin diversificación supone "
        "correlación positiva perfecta entre los activos."
    )

    st.divider()

    st.subheader("Drawdown del portafolio")

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=drawdown.index,
        y=drawdown,
        name="Portafolio",
        fill="tozeroy",
        line=dict(color="#E74C3C")
    ))

    fig.add_trace(go.Scatter(
        x=dd_bench.index,
        y=dd_bench,
        name="SPY",
        line=dict(color="#94A3B8", dash="dash")
    ))

    fig.update_yaxes(tickformat=".0%")

    st.plotly_chart(
        fig, use_container_width=True
    )


# ==========================================
# 5. CONCLUSIONES
# ==========================================

with t5:

    st.subheader("Conclusiones para inversionistas")

    st.markdown(f"""
### Rendimiento

Una inversión inicial de **USD {capital:,.2f}**
se habría convertido en **USD {valor_actual:,.2f}**,
con una rentabilidad acumulada del **{rentabilidad:.2%}**,
frente al **{rent_bench:.2%}** del benchmark SPY.

### Riesgo y diversificación

El portafolio presenta una volatilidad anualizada
del **{volatilidad:.2%}** y una máxima caída del
**{drawdown.min():.2%}**.

La combinación de los tres activos permitió obtener
una reducción de la volatilidad de
**{beneficio_div*100:.2f} puntos porcentuales**
frente al escenario de correlación positiva perfecta.

### Valor en Riesgo

El VaR histórico diario al 95% corresponde a un
umbral de pérdida estimado de **USD {var95:,.2f}**.

### Perfil del inversionista

Portafolio orientado al crecimiento del capital,
con exposición a empresas tecnológicas y de
servicios de comunicación, apropiado para un
perfil con alta tolerancia al riesgo.

### Limitaciones

El análisis supone rebalanceo diario y no incluye
impuestos, costos de transacción ni riesgo cambiario.

### Fuentes de información

- Yahoo Finance.
- Federal Reserve Economic Data (FRED).
- Análisis financiero desarrollado en Google Colab.
""")

    st.caption(
        "Los rendimientos pasados no garantizan "
        "rendimientos futuros."
    )


# ==========================================
# PIE DE PAGINA
# ==========================================

st.divider()

st.caption(
    "Global Growth Portfolio | "
    "Instituto Tecnológico Metropolitano | "
    "Diana Marcela Naar Álvarez | 2026"
)
