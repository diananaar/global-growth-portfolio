import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy.stats import norm, jarque_bera

st.set_page_config(
    page_title="Global Growth Portfolio",
    page_icon="📈",
    layout="wide"
)

# PORTADA DEL PROYECTO

st.markdown("""
<div style="text-align: center; padding: 25px 10px;">

    <p style="color: #94A3B8; font-size: 17px;">
        INSTITUTO TECNOLÓGICO METROPOLITANO
    </p>

    <h1 style="color: #38BDF8; font-size: 42px;">
        GLOBAL GROWTH PORTFOLIO
    </h1>

    <h3 style="color: #F1F5F9;">
        Dashboard de análisis financiero y gestión del riesgo
    </h3>

    <p style="color: #CBD5E1; font-size: 20px;">
        Diana Marcela Naar Álvarez
    </p>

    <p style="color: #94A3B8; font-size: 16px;">
        2026
    </p>

</div>
""", unsafe_allow_html=True)

st.markdown("""
### Objetivo

Analizar el comportamiento financiero de un portafolio de
inversión conformado por Apple, Microsoft y Alphabet,
mediante herramientas de programación, estadística y
visualización interactiva, con el propósito de evaluar
su rentabilidad, riesgo y diversificación frente al
benchmark SPY, facilitando la interpretación de los
resultados y la toma de decisiones financieras.
""")

st.divider()

activos = ["AAPL", "MSFT", "GOOGL"]
benchmark = "SPY"
pesos = pd.Series([1/3]*3, index=activos)

# Menú lateral
st.sidebar.header("Configuración del portafolio")

hoy = pd.Timestamp.now(tz="America/New_York").date()

inicio = st.sidebar.date_input(
    "Fecha inicial",
    (pd.Timestamp(hoy) -
     pd.DateOffset(years=2, days=7)).date()
)

fin = st.sidebar.date_input(
    "Fecha final", hoy, max_value=hoy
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

@st.cache_data(ttl=3600)
def descargar(inicio, fin):
    datos = yf.download(
        activos + [benchmark],
        start=inicio,
        end=pd.Timestamp(fin) + pd.Timedelta(days=1),
        auto_adjust=True,
        progress=False
    )
    return datos["Close"].reindex(
        columns=activos + [benchmark]
    ).dropna()

if inicio >= fin:
    st.error("Selecciona un período válido.")
    st.stop()

try:
    precios = descargar(inicio, fin)
except Exception:
    st.error("No fue posible descargar los datos.")
    st.stop()

if len(precios) < 3:
    st.warning("No hay suficientes datos para analizar.")
    st.stop()

# Rendimientos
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

q05 = rend_port.quantile(0.05)
var95 = valor_port.iloc[-1] * (1 - np.exp(q05))

# Indicadores principales
c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Capital final",
    f"USD {valor_port.iloc[-1]:,.2f}"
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
    "Máxima caída",
    f"{drawdown.min():.2%}"
)

st.caption(
    f"Período analizado: {precios.index[0].date()} "
    f"al {precios.index[-1].date()}"
)

# Pestañas
t1, t2, t3, t4, t5 = st.tabs([
    "Resumen general",
    "Activos",
    "Rentabilidad",
    "Riesgo financiero",
    "Conclusiones"
])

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

        st.plotly_chart(fig, use_container_width=True)

    with derecha:

        st.subheader("Evolución de la inversión")

        valores = pd.DataFrame({
            "Portafolio": valor_port,
            "SPY": valor_bench
        })

        fig = px.line(
            valores,
            labels={"value": "USD", "variable": "Serie"}
        )

        st.plotly_chart(fig, use_container_width=True)

    st.success(
        f"Ganancia acumulada: "
        f"USD {valor_port.iloc[-1]-capital:,.2f}"
    )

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
            title="Precios normalizados en base 100"
        )

        st.plotly_chart(fig, use_container_width=True)

        fig = px.box(
            rend[seleccion],
            title="Dispersión de los rendimientos diarios"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.dataframe(precios.tail(10))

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
        labels={"x": "Activo", "y": "Rentabilidad (%)"}
    )

    st.plotly_chart(fig, use_container_width=True)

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
        size_max=20,
        title="Mapa riesgo–rendimiento (%)"
    )

    fig.update_traces(
        textposition="top center",
        marker={"size": 14}
    )

    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(resumen.round(2))

with t4:

    st.subheader("Análisis del riesgo financiero")

    a, b, c = st.columns(3)

    a.metric("VaR histórico 95%", f"USD {var95:,.2f}")

    b.metric(
        "Prob. de rendimiento log. ≤ -2%",
        f"{(rend_port <= -0.02).mean():.2%}"
    )

    c.metric(
        "Correlación promedio",
        f"{rend[activos].corr().values[np.triu_indices(3,1)].mean():.2f}"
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

        st.plotly_chart(fig, use_container_width=True)

    with derecha:

        fig = go.Figure()

        fig.add_trace(go.Histogram(
            x=rend_port,
            histnorm="probability density",
            name="Rendimientos históricos",
            opacity=0.65
        ))

        x = np.linspace(
            rend_port.min(), rend_port.max(), 400
        )

        if rend_port.std() > 0:
            fig.add_trace(go.Scatter(
                x=x,
                y=norm.pdf(
                    x, rend_port.mean(), rend_port.std()
                ),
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

        st.plotly_chart(fig, use_container_width=True)

    fig = px.area(
        drawdown * 100,
        title="Drawdown del portafolio",
        labels={"value": "Caída (%)"}
    )

    fig.update_traces(line_color="#E74C3C")

    st.plotly_chart(fig, use_container_width=True)

    jb = jarque_bera(rend_port)

    st.write(f"Jarque-Bera: p-valor = {jb.pvalue:.4g}")

    if jb.pvalue < 0.05:
        st.warning("Se rechaza la hipótesis de normalidad.")
    else:
        st.info("No se rechaza la hipótesis de normalidad.")

with t5:

    st.subheader("Conclusiones para inversionistas")

    st.markdown(f"""
    ### Rendimiento

    Una inversión inicial de **USD {capital:,.2f}**
    se habría convertido en **USD {valor_port.iloc[-1]:,.2f}**,
    con una rentabilidad acumulada del **{rentabilidad:.2%}**,
    frente al **{rent_bench:.2%}** del benchmark SPY.

    ### Riesgo

    El portafolio presenta una volatilidad anualizada
    del **{volatilidad:.2%}** y una máxima caída
    del **{drawdown.min():.2%}**.

    ### Perfil del inversionista

    Portafolio orientado al crecimiento del capital,
    con exposición a empresas tecnológicas y de
    servicios de comunicación.

    ### Limitaciones

    El análisis supone rebalanceo diario y no incluye
    impuestos ni costos de transacción.
    """)

    st.warning(
        "Los rendimientos pasados no garantizan "
        "rendimientos futuros."
    )

st.divider()
st.caption(
    "Global Growth Portfolio | Proyecto académico "
    "| Fuente: Yahoo Finance | Python y Streamlit"
)


# =====================================================
# COMPLEMENTO DEL DASHBOARD - GLOBAL GROWTH PORTFOLIO
# =====================================================

from scipy import stats
from urllib.request import urlopen
from io import BytesIO
