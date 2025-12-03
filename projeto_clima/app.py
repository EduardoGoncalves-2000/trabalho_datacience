import pandas as pd
import plotly.express as px
import streamlit as st
from pathlib import Path
from sklearn.linear_model import LinearRegression

from src.data_utils import ensure_dirs, load_pipeline, event_counts, summarize_countries

TYPE_LABELS = {
    "drought": "Seca",
    "flood": "Enchente",
    "storm": "Tempestade/Ciclone",
    "temperature": "Temperatura extrema",
    "wildfire": "Incendio florestal",
    "landslide": "Deslizamento",
    "tsunami": "Tsunami",
    "earthquake": "Terremoto",
}

st.set_page_config(page_title="Catastrofes Climaticas", layout="wide")


@st.cache_data
def load_processed(file_path: str):
    """Carrega e processa os dados, cacheando para acelerar o app."""
    ensure_dirs()
    country_year, country_summary, schema, silhouette = load_pipeline(Path(file_path))
    return country_year, country_summary, schema, silhouette


@st.cache_data
def load_events(file_path: str):
    """Conta eventos por pais, tipo e ano."""
    country_counts, global_type_counts, year_counts, schema = event_counts(Path(file_path))
    return country_counts, global_type_counts, year_counts, schema


@st.cache_data
def load_processed_dir(dir_path: str = "data/processed"):
    """
    Carrega todos os CSVs ja processados da pasta data/processed (ou equivalente).
    Espera encontrar:
      - climate_country_year.csv
      - climate_country_event_counts.csv
      - climate_type_event_counts.csv
      - climate_year_event_counts.csv
    O resumo por pais e silhueta sao recalculados a partir de country_year.
    """
    base = Path(dir_path)
    country_year_path = base / "climate_country_year.csv"
    country_event_counts_path = base / "climate_country_event_counts.csv"
    type_event_counts_path = base / "climate_type_event_counts.csv"
    year_event_counts_path = base / "climate_year_event_counts.csv"

    missing = [
        p for p in [
            country_year_path,
            country_event_counts_path,
            type_event_counts_path,
            year_event_counts_path,
        ] if not p.exists()
    ]
    if missing:
        missing_str = ", ".join(str(p) for p in missing)
        raise FileNotFoundError(f"Arquivos faltando na pasta processada: {missing_str}")

    country_year = pd.read_csv(country_year_path)
    country_summary, silhouette = summarize_countries(country_year)
    country_counts = pd.read_csv(country_event_counts_path)
    global_type_counts = pd.read_csv(type_event_counts_path)
    year_counts = pd.read_csv(year_event_counts_path)
    return country_year, country_summary, "processed", silhouette, country_counts, global_type_counts, year_counts


def format_number(x: float) -> str:
    if x >= 1e9:
        return f"{x/1e9:.1f} bi"
    if x >= 1e6:
        return f"{x/1e6:.1f} mi"
    if x >= 1e3:
        return f"{x/1e3:.1f} mil"
    return f"{x:,.0f}"


def project_metric(country_year: pd.DataFrame, metric: str, target_year: int, min_years: int = 3) -> pd.DataFrame:
    """Projecao linear simples por pais para um dado ano alvo."""
    rows = []
    grouped = (
        country_year[["country", "iso_code", "Year", metric]]
        .groupby(["country", "iso_code"])
    )
    for (country, iso), g in grouped:
        if len(g) < min_years:
            continue
        if g[metric].sum() == 0:
            continue
        X = g["Year"].values.reshape(-1, 1)
        y = g[metric].values
        model = LinearRegression()
        model.fit(X, y)
        pred = float(model.predict([[target_year]])[0])
        pred = max(pred, 0)
        rows.append(
            {
                "country": country,
                "iso_code": iso,
                "projection": pred,
            }
        )
    if not rows:
        return pd.DataFrame(columns=["country", "iso_code", "projection"])
    return pd.DataFrame(rows).sort_values("projection", ascending=False)


def main():
    st.title("Catastrofes Climaticas: onde elas mais acontecem?")
    st.caption("Fonte: EM-DAT ou dataset Kaggle (informe o CSV)")

    load_mode = st.sidebar.radio(
        "Como carregar os dados?",
        (
            "Processar CSV bruto (EM-DAT/Kaggle)",
            "Usar pasta com CSVs processados (data/processed)",
        ),
    )

    data_file = None
    processed_dir = None
    if load_mode.startswith("Processar"):
        data_file = st.sidebar.text_input(
            "Caminho do CSV bruto",
            value="data/natural_disasters_emdat.csv",
            help="Use um CSV do Kaggle (ex.: natural disasters 1900-2021) ou o EM-DAT.",
        )
    else:
        processed_dir = st.sidebar.text_input(
            "Pasta com CSVs processados",
            value="data/processed",
            help="A pasta deve conter climate_country_year.csv, climate_country_event_counts.csv, climate_type_event_counts.csv e climate_year_event_counts.csv.",
        )

    try:
        with st.spinner("Carregando dados..."):
            if load_mode.startswith("Processar"):
                country_year, country_summary, schema, silhouette = load_processed(data_file)
                country_counts, global_type_counts, year_counts, _ = load_events(data_file)
            else:
                (
                    country_year,
                    country_summary,
                    schema,
                    silhouette,
                    country_counts,
                    global_type_counts,
                    year_counts,
                ) = load_processed_dir(processed_dir)
    except FileNotFoundError as err:
        st.error(f"Arquivo ou pasta nao encontrado: {err}")
        st.stop()
    except Exception as err:
        st.error(f"Erro ao carregar dados: {err}")
        st.stop()

    st.sidebar.header("Filtros")
    years = (int(country_year["Year"].min()), int(country_year["Year"].max()))
    year_range = st.sidebar.slider("Selecione o intervalo de anos", years[0], years[1], years)

    metric = st.sidebar.selectbox(
        "Metrica para ranking",
        {
            "climate_affected": "Pessoas afetadas",
            "climate_deaths": "Mortes",
            "climate_damages": "Prejuizo US$",
        },
        format_func=lambda k: {
            "climate_affected": "Pessoas afetadas",
            "climate_deaths": "Mortes",
            "climate_damages": "Prejuizo US$",
        }[k],
    )

    filtered = country_year[
        (country_year["Year"] >= year_range[0]) & (country_year["Year"] <= year_range[1])
    ]

    ranking = (
        filtered.groupby(["country", "iso_code"])[metric]
        .sum()
        .reset_index()
        .sort_values(metric, ascending=False)
    )

    top_n = st.sidebar.slider("Quantos paises no ranking?", 5, 30, 10)
    top_countries = ranking.head(top_n)

    st.subheader("Ranking por impacto")
    fig_bar = px.bar(
        top_countries.sort_values(metric),
        x=metric,
        y="country",
        color="country",
        orientation="h",
        labels={"country": "Pais", metric: metric},
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")
    st.subheader("Mapa coropletico (quando houver ISO3)")
    if top_countries["iso_code"].notna().any():
        fig_map = px.choropleth(
            ranking,
            locations="iso_code",
            color=metric,
            hover_name="country",
            color_continuous_scale="YlOrRd",
            title="Impacto total no periodo selecionado",
        )
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.info("Sem codigos ISO suficientes para montar o mapa.")

    st.markdown("---")
    st.subheader("Serie temporal")
    default_countries = top_countries["country"].head(5).tolist()
    selected_countries = st.multiselect(
        "Selecione paises para comparar", options=ranking["country"], default=default_countries
    )
    ts = (
        filtered[filtered["country"].isin(selected_countries)]
        .groupby(["Year", "country"])[["climate_affected", "climate_deaths"]]
        .sum()
        .reset_index()
    )
    fig_line = px.line(
        ts,
        x="Year",
        y="climate_affected",
        color="country",
        labels={"climate_affected": "Pessoas afetadas", "Year": "Ano"},
    )
    st.plotly_chart(fig_line, use_container_width=True)

    st.markdown("---")
    st.subheader("Eventos: onde e quais mais ocorrem")
    col3, col4 = st.columns([2, 1])
    with col3:
        top_events = (
            country_counts.sort_values("events_total", ascending=False)
            .head(15)
            .rename(columns={"events_total": "Eventos"})
        )
        fig_ev = px.bar(
            top_events,
            x="Eventos",
            y="country",
            orientation="h",
            title="Top paises por numero de desastres climaticos",
        )
        st.plotly_chart(fig_ev, use_container_width=True)
    with col4:
        donut_df = global_type_counts.copy()
        donut_df["type_label"] = donut_df["type"].map(TYPE_LABELS).fillna(donut_df["type"])
        fig_donut = px.pie(
            donut_df,
            names="type_label",
            values="events",
            title="Distribuicao de eventos por tipo",
            hole=0.4,
        )
        st.plotly_chart(fig_donut, use_container_width=True)

    st.subheader("Serie temporal de eventos")
    fig_evt_ts = px.line(
        year_counts,
        x="Year",
        y="events_total",
        labels={"events_total": "Eventos", "Year": "Ano"},
        title="Numero de desastres climaticos por ano",
    )
    st.plotly_chart(fig_evt_ts, use_container_width=True)

    st.markdown("---")
    st.subheader("Ranking por tipo de evento")
    available_types = global_type_counts["type"].unique().tolist()
    label_to_raw = {TYPE_LABELS.get(t, t): t for t in available_types}
    selected_label = st.selectbox("Escolha o tipo", list(label_to_raw.keys()))
    selected_type = label_to_raw[selected_label]
    type_col = f"event_{selected_type}"

    if type_col in country_counts.columns:
        top_type = (
            country_counts.sort_values(type_col, ascending=False)
            .head(15)
            .rename(columns={type_col: "Eventos"})
        )
        fig_type = px.bar(
            top_type,
            x="Eventos",
            y="country",
            orientation="h",
            title=f"Top paises por {selected_type}",
        )
        st.plotly_chart(fig_type, use_container_width=True)
    else:
        st.info("Esse tipo nao esta presente no dataset atual.")

    st.markdown("---")
    st.subheader("Projecao simples (tendencia linear)")
    forecast_metric = st.selectbox(
        "Metrica para projetar",
        {
            "climate_affected": "Pessoas afetadas",
            "climate_deaths": "Mortes",
            "climate_damages": "Prejuizo US$",
        },
        format_func=lambda k: {
            "climate_affected": "Pessoas afetadas",
            "climate_deaths": "Mortes",
            "climate_damages": "Prejuizo US$",
        }[k],
    )
    # Define intervalo de projecao: do ano max +1 ate +30
    min_proj = years[1] + 1
    max_proj = years[1] + 30
    default_proj = min(years[1] + 10, max_proj)
    target_year = st.slider(
        "Ano alvo da projecao (tendencia linear por pais)",
        min_proj,
        max_proj,
        default_proj,
    )
    forecast_df = project_metric(country_year, forecast_metric, target_year)
    if forecast_df.empty:
        st.info("Sem dados suficientes para projetar (precisa de pelo menos 3 anos por pais).")
    else:
        top_forecast = forecast_df.head(15)
        fig_forecast = px.bar(
            top_forecast.sort_values("projection"),
            x="projection",
            y="country",
            orientation="h",
            labels={"projection": f"Projecao {target_year}", "country": "Pais"},
            title=f"Top paises projetados para {target_year}",
        )
        st.plotly_chart(fig_forecast, use_container_width=True)
        st.caption("Projecao puramente linear; nao e previsao realista, apenas tendencia dos historicos.")

    st.markdown("---")
    st.subheader("Tabela resumida por pais")
    display_cols = [
        "country",
        "risk_level",
        "total_affected_per_year",
        "total_deaths_per_year",
        "total_damages_usd_per_year",
        "mean_affected_rate_per_100k",
    ]
    st.dataframe(
        country_summary[display_cols].sort_values("total_affected_per_year", ascending=False),
        use_container_width=True,
    )


if __name__ == "__main__":
    main()
