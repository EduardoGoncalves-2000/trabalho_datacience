import argparse
from pathlib import Path
from typing import List

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.data_utils import PROCESSED_DIR, ensure_dirs, load_pipeline, event_counts

OUTPUT_DIR = Path("outputs")
FIGURES_DIR = OUTPUT_DIR / "figures"


def _setup_dirs() -> None:
    ensure_dirs()
    OUTPUT_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def plot_top_countries(df: pd.DataFrame, column: str, title: str, fname: str, top_n: int = 15) -> None:
    top = df.sort_values(column, ascending=False).head(top_n)
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=top,
        y="country",
        x=column,
        hue="risk_level",
        dodge=False,
        palette="mako",
    )
    plt.title(title)
    plt.xlabel(column.replace("_", " ").title())
    plt.ylabel("Pais")
    plt.legend(title="Risco")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / fname, dpi=150)
    plt.close()


def plot_top_countries_counts(country_counts: pd.DataFrame, fname: str, top_n: int = 15) -> None:
    top = country_counts.sort_values("events_total", ascending=False).head(top_n)
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=top,
        y="country",
        x="events_total",
        color="#4c72b0",
    )
    plt.title("Top paises por numero de desastres climaticos")
    plt.xlabel("Numero de eventos (anos com registro > 0 por tipo)")
    plt.ylabel("Pais")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / fname, dpi=150)
    plt.close()


def plot_type_share_counts(global_counts: pd.DataFrame, fname: str) -> None:
    plt.figure(figsize=(6, 6))
    plt.pie(
        global_counts["events"],
        labels=global_counts["type"],
        autopct="%1.1f%%",
        startangle=140,
    )
    plt.title("Distribuicao de eventos por tipo (contagem)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / fname, dpi=150)
    plt.close()


def plot_event_trend(year_counts: pd.DataFrame, fname: str) -> None:
    plt.figure(figsize=(10, 5))
    sns.lineplot(data=year_counts, x="Year", y="events_total")
    plt.title("Numero de desastres climaticos por ano")
    plt.xlabel("Ano")
    plt.ylabel("Eventos")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / fname, dpi=150)
    plt.close()


def plot_time_series(country_year: pd.DataFrame, countries: List[str], fname: str) -> None:
    ts = (
        country_year[country_year["country"].isin(countries)]
        .groupby(["Year", "country"])[["climate_affected", "climate_deaths"]]
        .sum()
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    sns.lineplot(data=ts, x="Year", y="climate_affected", hue="country", ax=axes[0])
    axes[0].set_title("Populacao afetada por ano")
    axes[0].set_ylabel("Pessoas")
    sns.lineplot(data=ts, x="Year", y="climate_deaths", hue="country", ax=axes[1])
    axes[1].set_title("Mortes por ano")
    axes[1].set_ylabel("Mortes")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / fname, dpi=150)
    plt.close()


def plot_global_trend(country_year: pd.DataFrame, fname: str) -> None:
    global_ts = (
        country_year.groupby("Year")[["climate_affected", "climate_deaths"]]
        .sum()
        .reset_index()
    )
    plt.figure(figsize=(10, 5))
    sns.lineplot(
        data=global_ts.melt(id_vars="Year", value_vars=["climate_affected", "climate_deaths"]),
        x="Year",
        y="value",
        hue="variable",
    )
    plt.title("Tendencia global de impactos de catastrofes climaticas")
    plt.ylabel("Total anual")
    plt.xlabel("Ano")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / fname, dpi=150)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline de analise de catastrofes climaticas")
    parser.add_argument(
        "--file",
        default="data/natural_disasters_emdat.csv",
        help="Caminho para o CSV (pode ser dataset Kaggle ou EM-DAT).",
    )
    args = parser.parse_args()

    _setup_dirs()
    data_path = Path(args.file)
    country_year, country_summary, schema, silhouette = load_pipeline(data_path)
    country_counts, global_type_counts, year_counts, _ = event_counts(data_path)

    # Salva dados processados
    country_year.to_csv(PROCESSED_DIR / "climate_country_year.csv", index=False)
    country_summary.to_csv(PROCESSED_DIR / "climate_country_summary.csv", index=False)
    country_counts.to_csv(PROCESSED_DIR / "climate_country_event_counts.csv", index=False)
    year_counts.to_csv(PROCESSED_DIR / "climate_year_event_counts.csv", index=False)
    global_type_counts.to_csv(PROCESSED_DIR / "climate_type_event_counts.csv", index=False)

    # Gráficos principais
    plot_top_countries(
        country_summary,
        column="total_affected",
        title="Top paises por pessoas afetadas (total 1900-2023)",
        fname="top_paises_afetados_total.png",
    )
    plot_top_countries(
        country_summary,
        column="mean_affected_rate_per_100k",
        title="Top paises por taxa media de afetados (por 100k)",
        fname="top_paises_afetados_percapita.png",
    )
    top5 = (
        country_summary.sort_values("total_affected", ascending=False)
        .head(5)["country"]
        .tolist()
    )
    plot_time_series(country_year, top5, fname="series_top5_afetados.png")
    plot_global_trend(country_year, fname="tendencia_global.png")
    plot_top_countries_counts(country_counts, fname="top_paises_eventos.png")
    plot_type_share_counts(global_type_counts, fname="donut_eventos_tipo.png")
    plot_event_trend(year_counts, fname="series_eventos_globais.png")

    # Destaques de texto
    print("==== Resumo rapido ====")
    print(f"Fonte detectada: {schema}")
    print(f"Paises no dataset: {country_summary.shape[0]}")
    print(f"Ano minimo: {country_year['Year'].min()} / Ano maximo: {country_year['Year'].max()}")
    print(f"Score de silhueta (clusters de risco): {silhouette:.3f}")
    print("\nTop 5 afetados (total de pessoas):")
    print(country_summary.sort_values('total_affected', ascending=False)[['country', 'total_affected', 'risk_level']].head(5))
    print("\nTop 5 taxa per capita media:")
    print(country_summary.sort_values('mean_affected_rate_per_100k', ascending=False)[['country', 'mean_affected_rate_per_100k', 'risk_level']].head(5))


if __name__ == "__main__":
    main()
