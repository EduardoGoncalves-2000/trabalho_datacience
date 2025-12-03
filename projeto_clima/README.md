# Projeto: Catastrofes Climaticas (1900-2020+)

Analisar onde ocorrem mais catastrofes climaticas e quais paises estao mais expostos, usando o dataset **EM-DAT** disponibilizado pelo Our World in Data (1900-2020). O foco e descobrir paises com maior quantidade de pessoas afetadas, mortes e prejuizos, alem de um ranking per capita e um agrupamento de risco.

## Estrutura do repositorio
- `data/natural_disasters_emdat.csv`: base bruta (baixada de https://github.com/owid/owid-datasets).
- `data/kaggle/` (opcional): coloque aqui qualquer CSV baixado do Kaggle (ex.: Natural Disasters Dataset 1900-2021).
- `data/processed/`: saidas do pipeline (`climate_country_year.csv`, `climate_country_summary.csv`).
- `analysis.py`: limpeza, agregacao, EDA, clustering e geracao de figuras.
- `app.py`: dashboard Streamlit para exploracao interativa.
- `src/data_utils.py`: funcoes reutilizaveis de ingestao, limpeza e modelagem.
- `outputs/figures/`: graficos gerados (ranking top paises, series temporais, tendencia global).
- `requirements.txt`: dependencias Python.

Observacao: datasets do Kaggle exigem login para download. Baixe manualmente pelo site do Kaggle e coloque o CSV em `data/kaggle/`.

## Como rodar
1) Criar o ambiente e instalar dependencias:
```
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
```

2) Executar a analise e gerar dados processados + figuras:
```
python analysis.py --file data/natural_disasters_emdat.csv
# ou para um CSV do Kaggle:
python analysis.py --file data/kaggle/natural_disasters_1900_2021.csv
```
Saidas ficam em `data/processed/` e `outputs/figures/`. O script imprime os top 5 paises e o score de silhueta do cluster de risco.

3) Rodar o dashboard interativo (Streamlit):
```
streamlit run app.py
```
No proprio sidebar do app voce pode indicar o caminho do CSV (EM-DAT ou Kaggle).

Filtros: intervalo de anos, metrica (afetados, mortes ou danos), quantidade de paises no ranking e selecao de paises para series temporais. Se o `pycountry` conseguir mapear o nome do pais para ISO3, o mapa e exibido automaticamente.

## Fluxo analitico implementado
- **Deteccao de schema**: aceita EM-DAT wide (colunas deaths_drought etc.) ou datasets long (um evento por linha, ex.: Kaggle). Se for long, tenta padronizar nomes (country, Year, disaster_type, deaths, affected, damages).
- **Limpeza**: renomeia colunas, preenche ausentes/infinitos com zero, tenta inferir codigo ISO3.
- **Focus climatico**: filtra tipos climaticos (seca, enchente, tempestade/ciclone, temperatura extrema, fogo, deslizamento).
- **Agregacao**: nivel pais-ano e nivel pais (totais, medias per capita, perdas economicas).
- **Modelagem**: KMeans (3 clusters) para criar um indice simples de risco (baixo/medio/alto); qualidade avaliada via silhueta.
- **Visualizacoes**: ranking de afetados totais e per capita, series dos top 5 paises, tendencia global de afetados e mortes.

## Como usar no relatorio PDF
- Use os CSVs de `data/processed/` como base para tabelas e graficos no notebook/Quarto.
- Inclua as figuras de `outputs/figures/` ou replique no notebook com os dados processados.
- Na secao de modelagem, reporte o score de silhueta e descreva os perfis dos clusters (alto = maiores afetados por ano, etc.).

## Insights iniciais (rodando `analysis.py` com EM-DAT)
- Paises com maiores numeros absolutos de pessoas afetadas no periodo: China, India, Bangladesh e Philippines (com a linha "World" representando o total global).
- Taxas per capita altas concentram-se em paises pequenos/insulares (ex.: Sao Tome and Principe, Palau, Kiribati).
- Tendencia global mostra crescimento forte de pessoas afetadas ao longo do seculo, indicando aumento de exposicao e/ou registro.

## Proximos passos sugeridos
- Diferenciar danos economicos em termos de % do PIB (ja disponivel na base) para analises de vulnerabilidade relativa.
- Adicionar series por tipo de evento (seca vs enchente vs tempestade) no dashboard para responder a subperguntas especificas.
- Enriquecer com variaveis climaticas (anomalia de temperatura, precipitacao) para explicar a propensao de cada pais.
