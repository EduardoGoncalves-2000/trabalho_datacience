import math
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

try:
    import pycountry
except ImportError:  # pragma: no cover - dependencia opcional
    pycountry = None

# Pastas básicas
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_FILE = DATA_DIR / "natural_disasters_emdat.csv"
PROCESSED_DIR = DATA_DIR / "processed"

# Tipos de desastre climáticos (exclui terremotos/volcânicos)
CLIMATE_TYPES: Tuple[str, ...] = (
    "drought",
    "flood",
    "storm",
    "temperature",
    "wildfire",
    "landslide",
)

CLIMATE_KEYWORDS = (
    ("drought", "drought"),
    ("flood", "flood"),
    ("storm", "storm"),
    ("hurricane", "storm"),
    ("cyclone", "storm"),
    ("typhoon", "storm"),
    ("tornado", "storm"),
    ("surge", "storm"),
    ("wind", "storm"),
    ("rain", "storm"),
    ("snow", "storm"),
    ("blizzard", "storm"),
    ("temperature", "temperature"),
    ("heat", "temperature"),
    ("cold", "temperature"),
    ("freeze", "temperature"),
    ("fire", "wildfire"),
    ("wildfire", "wildfire"),
    ("landslide", "landslide"),
    ("mudslide", "landslide"),
    ("avalanche", "landslide"),
)


def load_raw_data(path: Path = RAW_FILE) -> pd.DataFrame:
    """Lê o CSV bruto baixado do repositório OWID/EM-DAT."""
    return pd.read_csv(path)


def basic_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Renomeia colunas-chave, força tipos e preenche ausentes com zero."""
    df = df.rename(columns={"Entity": "country", "Code": "iso_code"})
    if "iso_code" not in df.columns:
        df["iso_code"] = pd.NA
    if "Year" in df.columns:
        df["Year"] = df["Year"].astype(int)

    numeric_cols = df.columns.difference(["country", "iso_code", "Year"])
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan).fillna(0)

    # Melhor esforço para preencher iso_code via pycountry
    if pycountry is not None and df["iso_code"].isna().any():
        def _to_iso(name: str):
            try:
                return pycountry.countries.lookup(name).alpha_3
            except Exception:
                return pd.NA

        df["iso_code"] = df["iso_code"].fillna(df["country"].map(_to_iso))
    return df


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Tenta padronizar nomes de colunas de datasets em formato 'evento por linha'."""
    rename_map = {}
    for col in df.columns:
        norm = col.lower().replace("_", " ").replace("-", " ").strip()
        if norm in {"country", "nation", "entity", "location", "name"}:
            rename_map[col] = "country"
        elif norm in {"iso", "iso3", "iso code", "alpha 3", "iso code alpha 3"}:
            rename_map[col] = "iso_code"
        elif norm in {"year", "iyear"}:
            rename_map[col] = "Year"
        elif "disaster" in norm or "hazard" in norm or "event" in norm or norm == "type":
            rename_map[col] = "disaster_type"
        elif "death" in norm or "fatalit" in norm or "killed" in norm:
            rename_map[col] = "deaths"
        elif "injur" in norm:
            rename_map[col] = "injured"
        elif "affect" in norm or "displaced" in norm or "homeless" in norm or "victim" in norm:
            rename_map[col] = "affected"
        elif "damage" in norm or "loss" in norm or "economic" in norm:
            rename_map[col] = "damages"
    if rename_map:
        df = df.rename(columns=rename_map)
    return df


def _map_disaster_type(value: str) -> str | None:
    if pd.isna(value):
        return None
    txt = str(value).lower()
    for kw, mapped in CLIMATE_KEYWORDS:
        if kw in txt:
            return mapped
    return None


def clean_events_long(df: pd.DataFrame) -> pd.DataFrame:
    """Limpa datasets em formato 'um evento por linha' (ex.: Kaggle)."""
    df = _normalize_columns(df)
    for required in ["country", "Year"]:
        if required not in df.columns:
            raise ValueError(f"Coluna obrigatoria ausente no dataset de eventos: {required}")

    # Cria colunas basicas se nao existirem
    for col in ["disaster_type", "deaths", "injured", "affected", "damages", "iso_code"]:
        if col not in df.columns:
            df[col] = np.nan if col in {"disaster_type", "iso_code"} else 0

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["Year"])

    numeric_cols = ["deaths", "injured", "affected", "damages"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, errors="coerce").fillna(0)

    df["climate_type"] = df["disaster_type"].apply(_map_disaster_type)
    df = df[df["climate_type"].notna()].copy()

    if pycountry is not None and df["iso_code"].isna().any():
        def _to_iso(name: str):
            try:
                return pycountry.countries.lookup(name).alpha_3
            except Exception:
                return pd.NA
        df["iso_code"] = df["iso_code"].fillna(df["country"].map(_to_iso))
    df["iso_code"] = df["iso_code"].fillna("UNK")
    return df


def build_country_year_events(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega dataset de eventos (linha a linha) para nivel pais-ano."""
    grouped = (
        df.groupby(["country", "iso_code", "Year"], dropna=False)
        .agg(
            climate_deaths=("deaths", "sum"),
            climate_affected=("affected", "sum"),
            climate_damages=("damages", "sum"),
        )
        .reset_index()
        .sort_values(["country", "Year"])
    )
    grouped["climate_affected_rate_per_100k"] = 0
    return grouped


def detect_schema(df: pd.DataFrame) -> str:
    """Detecta se o dataset esta em formato EM-DAT 'wide' ou eventos 'long'."""
    if any(col.startswith("deaths_") for col in df.columns):
        return "emdat_wide"
    normed = {c.lower().replace("_", " ").strip() for c in df.columns}
    if any("disaster" in c or "hazard" in c or c == "type" for c in normed):
        return "events_long"
    return "unknown"


def add_climate_aggregates(df: pd.DataFrame, climate_types: Iterable[str] = CLIMATE_TYPES) -> pd.DataFrame:
    """Calcula somatórios e taxas agregadas apenas para eventos climáticos."""
    df = df.copy()
    deaths_cols = [f"deaths_{t}" for t in climate_types]
    affected_cols = [f"total_affected_{t}" for t in climate_types]
    damages_cols = [f"total_damages_{t}" for t in climate_types]
    rate_cols = [f"total_affected_rate_per_100k_{t}" for t in climate_types]

    df["climate_deaths"] = df[deaths_cols].sum(axis=1)
    df["climate_affected"] = df[affected_cols].sum(axis=1)
    df["climate_damages"] = df[damages_cols].sum(axis=1)

    # Média das taxas por 100k, ignorando zeros (que significam ausência)
    df["climate_affected_rate_per_100k"] = (
        df[rate_cols].replace(0, np.nan).mean(axis=1).fillna(0)
    )
    return df


def build_country_year(df: pd.DataFrame) -> pd.DataFrame:
    """Cria nível país-ano com métricas climáticas agregadas."""
    cols = [
        "country",
        "iso_code",
        "Year",
        "climate_deaths",
        "climate_affected",
        "climate_damages",
        "climate_affected_rate_per_100k",
    ]
    missing = set(cols) - set(df.columns)
    if missing:
        raise ValueError(f"Colunas faltantes para agregação país-ano: {missing}")

    country_year = (
        df[cols]
        .groupby(["country", "iso_code", "Year"], as_index=False, dropna=False)
        .sum()
        .sort_values(["country", "Year"])
    )
    return country_year


def _risk_clusters(features: pd.DataFrame, n_clusters: int = 3) -> Dict[str, object]:
    """Executa KMeans e devolve rótulos + qualidade."""
    scaler = StandardScaler()
    X = scaler.fit_transform(features)
    kmeans = KMeans(n_clusters=n_clusters, n_init=15, random_state=42)
    labels = kmeans.fit_predict(X)
    sil = silhouette_score(X, labels) if len(set(labels)) > 1 else math.nan
    return {"labels": labels, "silhouette": sil, "model": kmeans, "scaler": scaler}


def summarize_countries(country_year: pd.DataFrame) -> Tuple[pd.DataFrame, float]:
    """Agrupa métricas por país e gera um nível de risco via cluster."""
    if "climate_affected_rate_per_100k" not in country_year.columns:
        country_year = country_year.copy()
        country_year["climate_affected_rate_per_100k"] = 0

    summary = (
        country_year.groupby(["country", "iso_code"], dropna=False)
        .agg(
            years_recorded=("Year", "nunique"),
            total_deaths=("climate_deaths", "sum"),
            total_affected=("climate_affected", "sum"),
            total_damages_usd=("climate_damages", "sum"),
            mean_affected_rate_per_100k=("climate_affected_rate_per_100k", "mean"),
        )
        .reset_index()
    )

    for col in ["total_deaths", "total_affected", "total_damages_usd"]:
        summary[f"{col}_per_year"] = summary[col] / summary["years_recorded"].clip(lower=1)

    feature_cols = [
        "total_affected_per_year",
        "total_deaths_per_year",
        "total_damages_usd_per_year",
        "mean_affected_rate_per_100k",
    ]
    clusters = _risk_clusters(summary[feature_cols])
    summary["risk_cluster"] = clusters["labels"]

    # Traduz cluster numérico para rótulo legível com base em afetados/ano
    order = (
        summary.groupby("risk_cluster")["total_affected_per_year"].mean().sort_values()
    )
    label_map = {cluster: rank for rank, cluster in enumerate(order.index)}
    levels = {0: "Baixo", 1: "Médio", 2: "Alto"}
    summary["risk_level"] = summary["risk_cluster"].map(
        lambda c: levels.get(label_map.get(c, 1), "Médio")
    )
    return summary, clusters["silhouette"]


def load_pipeline(path: Path = RAW_FILE) -> Tuple[pd.DataFrame, pd.DataFrame, str, float]:
    """Carrega e processa qualquer dataset detectado (EM-DAT wide ou eventos long)."""
    df = load_raw_data(path)
    schema = detect_schema(df)
    if schema == "emdat_wide":
        cleaned = basic_clean(df)
        climate = add_climate_aggregates(cleaned)
        country_year = build_country_year(climate)
    else:
        events = clean_events_long(df)
        country_year = build_country_year_events(events)

    country_summary, silhouette = summarize_countries(country_year)
    return country_year, country_summary, schema, silhouette


def _available_metric(df: pd.DataFrame, disaster: str) -> str | None:
    """Retorna a primeira coluna disponível para o tipo (afetados->mortes->danos)."""
    candidates = [
        f"total_affected_{disaster}",
        f"deaths_{disaster}",
        f"total_damages_{disaster}",
    ]
    for c in candidates:
        if c in df.columns:
            return c
    return None


def event_counts(path: Path = RAW_FILE) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    """
    Gera contagem de eventos por país, por tipo e por ano.
    Para EM-DAT wide: considera 1 evento em um ano se métricas > 0 para aquele tipo.
    Para datasets long (Kaggle): cada linha é tratada como um evento.
    Retorna (country_counts, global_type_counts, year_counts, schema_detectado).
    """
    df = load_raw_data(path)
    schema = detect_schema(df)

    if schema == "emdat_wide":
        df = basic_clean(df)
        # cria indicadores de evento por tipo
        event_cols = []
        for t in CLIMATE_TYPES:
            col = _available_metric(df, t)
            if col is None:
                continue
            ev_col = f"event_{t}"
            df[ev_col] = (df[col] > 0).astype(int)
            event_cols.append(ev_col)
        df["events_total"] = df[event_cols].sum(axis=1)

        country_counts = (
            df.groupby("country")[event_cols + ["events_total"]].sum().reset_index()
        )
        global_type_counts = (
            df[event_cols]
            .sum()
            .reset_index()
            .rename(columns={"index": "type", 0: "events"})
        )
        global_type_counts["type"] = global_type_counts["type"].str.replace(
            "event_", "", regex=False
        )
        year_counts = (
            df.groupby("Year")[event_cols + ["events_total"]].sum().reset_index()
        )

    else:  # events_long
        events = clean_events_long(df)
        events["event"] = 1
        country_counts = (
            events.pivot_table(
                index="country",
                columns="climate_type",
                values="event",
                aggfunc="count",
                fill_value=0,
            )
            .reset_index()
        )
        # normaliza nomes das colunas para event_{type}
        event_cols = [c for c in country_counts.columns if c != "country"]
        country_counts = country_counts.rename(columns={c: f"event_{c}" for c in event_cols})
        event_cols = [c for c in country_counts.columns if c.startswith("event_")]
        country_counts["events_total"] = country_counts[event_cols].sum(axis=1)

        global_type_counts = (
            events.groupby("climate_type")["event"].sum().reset_index()
        )
        global_type_counts.columns = ["type", "events"]

        year_counts = events.groupby("Year")["event"].sum().reset_index()
        year_counts = year_counts.rename(columns={"event": "events_total"})

    return country_counts, global_type_counts, year_counts, schema


def ensure_dirs() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
