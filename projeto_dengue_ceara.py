# %% [markdown]
# # Previsão do nível de alerta de dengue em municípios do Ceará
#
# Disciplina: Aprendizagem de Máquina, Modalidade 1 (projeto com dados públicos).
#
# Dupla: Pedro Dylan e Licia Barreto.
#
# Este notebook reúne, de ponta a ponta, o pipeline descrito na proposta do projeto:
#
# 1. Coleta das séries semanais do InfoDengue para os municípios do Ceará, com a lista de municípios vinda da API do IBGE.
# 2. Exploração inicial dos dados: volume, cobertura, valores ausentes e distribuição do alvo.
# 3. Preparação: painel município × semana, atributos defasados e alvo no futuro.
# 4. Divisão temporal em treino, validação e teste, sem embaralhar.
# 5. Modelos: baseline de persistência, regressão logística, Random Forest e LightGBM, com busca de hiperparâmetros por validação temporal.
# 6. Avaliação com dois alvos, o multiclasse (níveis 1 a 4) e o binário (alerta sim ou não).
# 7. Comparação entre os dois alvos na detecção de alertas.
# 8. Circularidade do `p_rt1`: ablações que retiram essa variável e os níveis passados.
# 9. Importância das variáveis, por permutação.
#
# O mesmo código roda no Colab e em uma máquina local, seja em Jupyter ou como script (`python projeto_dengue_ceara.py`). Na primeira execução ele instala os pacotes que faltarem. Tudo o que ele produz fica na pasta do projeto (`PASTA`): as tabelas em CSV e o log de execução em `resultados/`, as figuras em `figuras/` e um arquivo `saidas_projeto.zip` com os dois conjuntos.
#
# A pergunta do projeto é se o histórico recente de casos, a transmissibilidade (Rt) e o clima de um município cearense permitem prever, com *k* semanas de antecedência, o nível de alerta de dengue (1 = verde, 2 = amarelo, 3 = laranja, 4 = vermelho).

# %% [markdown]
# ## 0. Configuração
#
# Os parâmetros que a dupla pode querer mudar ficam todos na célula abaixo. As decisões de projeto, como os horizontes, os períodos de treino, validação e teste e os alvos avaliados, entram justificadas no relatório.
#
# O perfil de execução controla o tamanho do experimento:
#
# | Perfil | Uso | Municípios | Horizontes | Combinações por busca | Sementes |
# |---|---|---|---|---|---|
# | `teste` | conferir se tudo funciona na máquina, em poucos minutos | 20 | 1 e 4 | 2 | 2 |
# | `rapido` | resultados parciais, em algumas dezenas de minutos | todos | 1, 2 e 4 | 4 | 2 |
# | `completo` | resultados finais | todos | 1, 2 e 4 | 10 | 3 |
#
# Na execução com dados reais, o perfil `completo` (184 municípios, horizontes de 1, 2 e 4 semanas, dois alvos e as ablações) levou cerca de 127 minutos, dos quais 88 de experimentos. O tempo varia com a máquina.

# %%
# Configuração
UF = "CE"                       # sigla da UF; a lista de municípios vem do IBGE
DOENCA = "dengue"               # dengue, chikungunya ou zika
ANO_INICIO, ANO_FIM = 2015, 2025

PERFIL = "completo"             # "teste", "rapido" ou "completo"
MODOS_ALVO = ["multiclasse", "binario"]   # multiclasse: níveis 1 a 4; binario: alerta sim ou não
LIMIAR_ALERTA = 3               # nível a partir do qual consideramos alerta

# Divisão temporal (pela data da semana de referência t)
FIM_TREINO = "2021-12-31"
FIM_VALIDACAO = "2023-12-31"    # o que vem depois é teste
SEMANAS_DESCARTE_FINAL = 8      # as semanas mais recentes ainda são revisadas pelo InfoDengue e ficam de fora

# Escopo de municípios
MIN_SEMANAS = 150               # mínimo de semanas com dados para o município entrar
POP_MIN = 0                     # população mínima (mediana); 0 = sem filtro
LIMIAR_AUSENCIA = 0.6           # colunas com mais ausência que isso são descartadas

PASTA = "projeto_dengue_ce"     # pasta de saída, criada ao lado do notebook
USAR_DRIVE = False              # com True, cache e resultados ficam no Google Drive

PERFIS = {
    "teste":    dict(MAX_MUNICIPIOS=20, HORIZONTES=[1, 4], N_ITER_BUSCA=2, SEMENTES=[0, 1], N_SPLITS_CV=3, FRACAO_BUSCA=1.0),
    "rapido":   dict(MAX_MUNICIPIOS=None, HORIZONTES=[1, 2, 4], N_ITER_BUSCA=4, SEMENTES=[0, 1], N_SPLITS_CV=3, FRACAO_BUSCA=0.3),
    "completo": dict(MAX_MUNICIPIOS=None, HORIZONTES=[1, 2, 4], N_ITER_BUSCA=10, SEMENTES=[0, 1, 2], N_SPLITS_CV=4, FRACAO_BUSCA=0.5),
}
_perfil = PERFIS[PERFIL]
MAX_MUNICIPIOS = _perfil["MAX_MUNICIPIOS"]   # None = todos os municípios do escopo
HORIZONTES = _perfil["HORIZONTES"]           # o nível é previsto k semanas à frente
N_ITER_BUSCA = _perfil["N_ITER_BUSCA"]       # combinações testadas por busca de hiperparâmetros
SEMENTES = _perfil["SEMENTES"]               # repetições dos modelos estocásticos
N_SPLITS_CV = _perfil["N_SPLITS_CV"]         # dobras da validação temporal (TimeSeriesSplit)
FRACAO_BUSCA = _perfil["FRACAO_BUSCA"]       # fração dos municípios usada só na busca de hiperparâmetros

# %%
import importlib.util, subprocess, sys

PACOTES = [("numpy", "numpy"), ("pandas", "pandas"), ("matplotlib", "matplotlib"), ("requests", "requests"),
           ("tqdm", "tqdm"), ("sklearn", "scikit-learn"), ("lightgbm", "lightgbm")]
faltando = [pip for imp, pip in PACOTES if importlib.util.find_spec(imp) is None]
if faltando:
    print("Instalando os pacotes que faltam:", ", ".join(faltando))
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *faltando])

import warnings, json, io, time, zipfile, datetime as dt
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import requests
from tqdm.auto import tqdm

try:
    from IPython import get_ipython
    EM_NOTEBOOK = get_ipython() is not None and hasattr(get_ipython(), "kernel")
except ImportError:
    EM_NOTEBOOK = False
if EM_NOTEBOOK:
    from IPython.display import display

import matplotlib
if not EM_NOTEBOOK:
    matplotlib.use("Agg")          # sem janelas: as figuras só são gravadas em arquivo
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 160)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
np.random.seed(0)

if USAR_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE = Path("/content/drive/MyDrive") / PASTA
else:
    BASE = Path(PASTA)

RAW, FIGS, SAIDA = BASE / "raw", BASE / "figuras", BASE / "resultados"
for p in (RAW, FIGS, SAIDA):
    p.mkdir(parents=True, exist_ok=True)

assert PERFIL in PERFIS
assert all(m in ("multiclasse", "binario") for m in MODOS_ALVO)


class Duplicador:
    """Escreve ao mesmo tempo na tela e no arquivo de log."""
    def __init__(self, *fluxos):
        self.fluxos = fluxos

    def write(self, texto):
        for f in self.fluxos:
            f.write(texto)

    def flush(self):
        for f in self.fluxos:
            f.flush()

    def __getattr__(self, nome):
        return getattr(self.fluxos[0], nome)


if not isinstance(sys.stdout, Duplicador):
    LOG = open(SAIDA / "log_execucao.txt", "a", encoding="utf-8")
    sys.stdout = Duplicador(sys.stdout, LOG)

INICIO_EXECUCAO = time.time()
print(f"\nExecução iniciada em {dt.datetime.now():%d/%m/%Y %H:%M:%S}, perfil '{PERFIL}'")
print("Pasta do projeto:", BASE.resolve())


def mostrar(tabela, nome=None, indice=True):
    """Exibe a tabela e, quando há nome, grava um CSV em resultados/ (UTF-8 com BOM, que o Excel abre com acentos)."""
    if nome:
        tabela.to_csv(SAIDA / f"{nome}.csv", index=indice, encoding="utf-8-sig")
    texto = tabela.to_string(index=indice)
    if EM_NOTEBOOK:
        LOG.write(texto + "\n\n")
        display(tabela)
    else:
        print(texto)


def salvar_figura(nome):
    """Grava a figura atual em figuras/ e, no notebook, também a mostra."""
    plt.savefig(FIGS / f"{nome}.png", bbox_inches="tight", dpi=150)
    if EM_NOTEBOOK:
        plt.show()
    plt.close()

# %% [markdown]
# ## 1. Coleta dos dados
#
# A fonte principal é o InfoDengue (`https://info.dengue.mat.br/api/alertcity`), que reúne notificações do SINAN, clima (REDEMET) e população (estimativas do IBGE) em séries semanais por município. A lista de municípios vem da API de localidades do IBGE (`servicodados.ibge.gov.br`), com o código IBGE de 7 dígitos que o InfoDengue chama de `geocode`.
#
# Cada município é baixado em CSV e guardado em `raw/<geocode>.csv`. Com isso o download fica congelado: o InfoDengue revisa as semanas recentes quando chegam notificações atrasadas, e uma nova baixa em outro dia pode trazer números um pouco diferentes. Apagar a pasta `raw/` força um novo download, inclusive quando os anos mudam.

# %%
URL_API = "https://info.dengue.mat.br/api/alertcity"


def listar_municipios(uf):
    """Municípios da UF (código IBGE + nome) pela API de localidades do IBGE."""
    url = f"https://servicodados.ibge.gov.br/api/v1/localidades/estados/{uf}/municipios"
    r = requests.get(url, timeout=60)
    r.raise_for_status()
    return pd.DataFrame([{"geocode": int(m["id"]), "municipio": m["nome"]} for m in r.json()])


def baixar_municipio(geocode, tentativas=3):
    """Série semanal de um município, vinda do cache ou da API; None quando não há dados."""
    arq, vazio = RAW / f"{geocode}.csv", RAW / f"{geocode}.vazio"
    if arq.exists():
        return pd.read_csv(arq)
    if vazio.exists():
        return None
    params = dict(geocode=geocode, disease=DOENCA, format="csv",
                  ew_start=1, ew_end=53, ey_start=ANO_INICIO, ey_end=ANO_FIM)
    for i in range(tentativas):
        try:
            r = requests.get(URL_API, params=params, timeout=90)
            if r.status_code == 200 and "[EE]" not in r.text[:300]:
                if not r.text.strip():
                    vazio.touch()
                    return None
                df = pd.read_csv(io.StringIO(r.text))
                if len(df) > 0 and "nivel" in df.columns:
                    df.to_csv(arq, index=False)
                    return df
                vazio.touch()
                return None
        except (requests.RequestException, ValueError):
            pass
        time.sleep(2 ** i)
    return None


def baixar_todos(municipios, workers=4):
    """Todos os municípios em paralelo, com poucos workers para não sobrecarregar a API."""
    dfs, falhas = [], []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(baixar_municipio, g): g for g in municipios["geocode"]}
        for f in tqdm(as_completed(futs), total=len(futs), desc="Municípios"):
            g = futs[f]
            df = f.result()
            if df is None:
                falhas.append(g)
            else:
                df = df.copy()
                df["geocode"] = g
                dfs.append(df)
    if not dfs:
        raise RuntimeError("Nenhum município foi baixado; a conexão pode ter falhado ou a API do InfoDengue pode estar fora do ar.")
    return pd.concat(dfs, ignore_index=True), falhas


def parse_data(s):
    """data_iniSE pode vir como texto (CSV) ou como milissegundos desde 1970 (JSON)."""
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s, unit="ms")
    return pd.to_datetime(s)

# %%
municipios = listar_municipios(UF)
print(f"{len(municipios)} municípios em {UF}")

bruto, falhas = baixar_todos(municipios)
bruto["data"] = parse_data(bruto["data_iniSE"])
if "pop" not in bruto.columns:
    bruto["pop"] = np.nan

manifesto = {
    "data_do_download_ou_cache": dt.datetime.now().isoformat(timespec="seconds"),
    "fonte": URL_API, "doenca": DOENCA, "uf": UF, "anos": [ANO_INICIO, ANO_FIM],
    "versao_modelo_infodengue": sorted(bruto["versao_modelo"].dropna().astype(str).unique().tolist())
                                if "versao_modelo" in bruto.columns else [],
    "municipios_na_uf": int(len(municipios)),
    "municipios_com_dados": int(bruto["geocode"].nunique()),
    "municipios_sem_dados_ou_falha": [int(g) for g in falhas],
    "linhas": int(len(bruto)),
}
(SAIDA / "manifesto_download.json").write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(manifesto, indent=2, ensure_ascii=False)[:1200])

# %% [markdown]
# ## 2. Exploração inicial dos dados
#
# Esta seção mostra que os dados existem, são acessíveis e sustentam o projeto. Os números e gráficos daqui alimentam a proposta.

# %%
print("Formato:", bruto.shape)
mostrar(bruto.head(), "amostra_dados", indice=False)
print("\nColunas disponíveis:")
print(", ".join(bruto.columns))

# %%
cobertura = bruto.groupby("geocode").agg(
    n_semanas=("data", "nunique"),
    inicio=("data", "min"),
    fim=("data", "max"),
    pop_mediana=("pop", "median"),
    pct_nivel_nulo=("nivel", lambda s: s.isna().mean()),
).join(municipios.set_index("geocode"))
cobertura.to_csv(SAIDA / "cobertura_municipios.csv", encoding="utf-8-sig")
mostrar(cobertura.sort_values("n_semanas").head(8))
print("\nResumo da cobertura (semanas por município):")
print(cobertura["n_semanas"].describe().round(1).to_string())

print("\nDistribuição do alvo (nivel) em todos os dados:")
print(bruto["nivel"].value_counts(normalize=True).sort_index().round(4).to_string())

# %%
CORES_NIVEL = ["#4caf50", "#ffd54f", "#ff9800", "#e53935"]   # verde, amarelo, laranja, vermelho

fig, axes = plt.subplots(2, 2, figsize=(13, 8))

axes[0, 0].hist(cobertura["n_semanas"], bins=25, color="#546e7a")
axes[0, 0].set(title="Semanas com dados por município", xlabel="nº de semanas", ylabel="municípios")

dist = bruto["nivel"].value_counts(normalize=True).sort_index()
axes[0, 1].bar([str(int(i)) for i in dist.index], dist.values,
               color=[CORES_NIVEL[int(i) - 1] for i in dist.index])
axes[0, 1].set(title="Distribuição do nível de alerta (desbalanceamento)", xlabel="nível", ylabel="proporção")

nivel_por_ano = pd.crosstab(bruto["data"].dt.year, bruto["nivel"], normalize="index")
nivel_por_ano.plot(kind="bar", stacked=True, ax=axes[1, 0], width=0.85,
                   color=[CORES_NIVEL[int(c) - 1] for c in nivel_por_ano.columns], legend=False)
axes[1, 0].set(title="Proporção de cada nível por ano", xlabel="ano", ylabel="proporção")

aus = bruto.drop(columns=["data", "data_iniSE", "geocode"], errors="ignore").isna().mean().sort_values(ascending=False).head(12)
axes[1, 1].barh(aus.index[::-1], aus.values[::-1], color="#8d6e63")
axes[1, 1].set(title="Colunas com mais valores ausentes", xlabel="proporção de ausentes")

plt.tight_layout()
salvar_figura("01_exploracao")

# %%
# série de Fortaleza (código IBGE 2304400) como exemplo; sem ela, vale o município com mais semanas
g_exemplo = 2304400 if 2304400 in cobertura.index else cobertura["n_semanas"].idxmax()
ex = bruto[bruto["geocode"] == g_exemplo].sort_values("data")
nome = cobertura.loc[g_exemplo, "municipio"]

fig, ax = plt.subplots(2, 1, figsize=(13, 6), sharex=True)
ax[0].plot(ex["data"], ex["casos_est"], color="#37474f", lw=1)
ax[0].set(title=f"{nome}: casos estimados por semana", ylabel="casos")
ax[1].step(ex["data"], ex["nivel"], where="post", color="#e53935", lw=1)
ax[1].set(title="Nível de alerta", ylabel="nível", yticks=[1, 2, 3, 4])
plt.tight_layout()
salvar_figura("02_serie_exemplo")

# %% [markdown]
# ## 3. Escopo: quais municípios entram
#
# Ficam de fora os municípios com poucas semanas de dados (cobertura esparsa) e os com população abaixo do mínimo configurado. A decisão de escopo se apoia na tabela de cobertura da seção anterior e entra justificada na proposta. No perfil `teste`, só os primeiros 20 municípios (pelo código IBGE) entram, para a execução ser rápida.

# %%
validos = cobertura[(cobertura["n_semanas"] >= MIN_SEMANAS) & (cobertura["pop_mediana"].fillna(0) >= POP_MIN)].index
if MAX_MUNICIPIOS:
    validos = sorted(validos)[:MAX_MUNICIPIOS]
print(f"Municípios no escopo: {len(validos)} de {len(cobertura)} com dados "
      f"({len(municipios)} no estado).")
escopo = bruto[bruto["geocode"].isin(validos)].copy()
if escopo.empty:
    raise ValueError("Nenhum município atende aos critérios de escopo; MIN_SEMANAS ou POP_MIN podem estar altos demais.")
print("Linhas no escopo:", len(escopo))

# %% [markdown]
# ## 4. Preparação dos dados
#
# O painel é regular: cada observação é um par município × semana. Os dados são ordenados por data e as semanas que faltam entram como linhas vazias, para que as defasagens (`shift`) correspondam sempre a semanas de calendário.
#
# O final da série é descartado, porque as últimas semanas são as mais revisadas pelo InfoDengue, por causa das notificações atrasadas.
#
# Os atributos usam só informação disponível até a semana *t*: valores da própria semana, defasagens de 1 a 4 semanas, médias móveis de 4 semanas, níveis anteriores, sazonalidade (seno e cosseno da semana do ano) e log da população.
#
# O alvo é o `nivel` na semana *t + k*. Como o nível é calculado a partir de incidência, Rt e temperatura, usar essas variáveis da própria semana do alvo causaria vazamento de dados, e por isso o alvo fica sempre no futuro. No alvo binário, a semana *t + k* conta como alerta quando o nível é 3 ou 4.

# %%
COLS_BASE = ["casos", "casos_est", "p_inc100k", "Rt", "p_rt1", "tempmin", "umidmax", "tweet"]
LAGS = [1, 2, 3, 4]
VARS_LAG = ["casos_est", "p_inc100k", "Rt", "tempmin", "umidmax"]
VARS_MM = ["casos_est", "tempmin", "umidmax"]


def construir_painel(df):
    """Painel semanal regular por município (semanas faltantes viram linhas vazias)."""
    cols = [c for c in COLS_BASE if c in df.columns]
    d = df[["geocode", "data", "nivel", "pop"] + cols].dropna(subset=["data"])
    d = d.sort_values(["geocode", "data"]).drop_duplicates(["geocode", "data"], keep="last")
    partes = []
    for g, x in d.groupby("geocode"):
        x = x.set_index("data").asfreq("7D")
        x["geocode"] = g
        partes.append(x.reset_index())
    return pd.concat(partes, ignore_index=True)


painel = construir_painel(escopo)
corte = painel["data"].max() - pd.Timedelta(weeks=SEMANAS_DESCARTE_FINAL)
painel = painel[painel["data"] <= corte].reset_index(drop=True)
print(f"Painel: {len(painel)} linhas, {painel['geocode'].nunique()} municípios, "
      f"{painel['data'].min().date()} a {painel['data'].max().date()}")

# colunas base com ausência excessiva são descartadas; 'tweet', por exemplo, costuma vir quase toda nula
aus = painel[[c for c in COLS_BASE if c in painel.columns]].isna().mean()
base_usadas = [c for c in aus.index if aus[c] <= LIMIAR_AUSENCIA]
print("Colunas base mantidas:", base_usadas)
print("Colunas descartadas por ausência:", [c for c in aus.index if c not in base_usadas] or "nenhuma")

# %%
def criar_atributos(p):
    p = p.sort_values(["geocode", "data"]).reset_index(drop=True)
    g = p.groupby("geocode")
    novas = {}
    for v in [v for v in VARS_LAG if v in base_usadas]:
        for l in LAGS:
            novas[f"{v}_lag{l}"] = g[v].shift(l)
    for v in [v for v in VARS_MM if v in base_usadas]:
        novas[f"{v}_mm4"] = g[v].transform(lambda s: s.rolling(4, min_periods=2).mean())
    novas["nivel_lag1"] = g["nivel"].shift(1)
    novas["nivel_lag2"] = g["nivel"].shift(2)
    semana = p["data"].dt.isocalendar().week.astype(int)
    novas["sem_sin"] = np.sin(2 * np.pi * semana / 52.18)
    novas["sem_cos"] = np.cos(2 * np.pi * semana / 52.18)
    novas["log_pop"] = np.log1p(p["pop"])
    p = pd.concat([p, pd.DataFrame(novas)], axis=1)
    p["nivel_atual"] = p["nivel"]
    return p


painel_feat = criar_atributos(painel)
FEATURES = (base_usadas
            + [c for c in painel_feat.columns if "_lag" in c or c.endswith("_mm4")]
            + ["nivel_atual", "sem_sin", "sem_cos", "log_pop"])
FEATURES = list(dict.fromkeys(FEATURES))
print(f"{len(FEATURES)} atributos:\n", ", ".join(FEATURES))


def adicionar_alvo(p, k, modo):
    """Alvo = nível na semana t+k; no modo binário, 1 quando o nível é pelo menos LIMIAR_ALERTA."""
    d = p.copy()
    y = d.groupby("geocode")["nivel"].shift(-k)
    if modo == "binario":
        yb = (y >= LIMIAR_ALERTA).astype(float)
        yb[y.isna()] = np.nan
        y = yb
    d["alvo"] = y
    d = d.dropna(subset=["alvo", "nivel_atual"])
    d["alvo"] = d["alvo"].astype(int)
    return d.sort_values(["data", "geocode"]).reset_index(drop=True)

# %% [markdown]
# ## 5. Divisão temporal (sem embaralhar)
#
# O treino vai até `FIM_TREINO`, a validação de `FIM_TREINO` até `FIM_VALIDACAO`, e o teste cobre o que vem depois.
#
# Para evitar vazamento entre períodos, uma linha só entra no treino se a semana do alvo (*t + k*) também cair no treino, e o mesmo vale para a validação. É o chamado *purge* nas fronteiras.
#
# O teste é usado uma vez, no final, com o modelo treinado em treino + validação.

# %%
def dividir(pk, k):
    fim_tr, fim_va = pd.Timestamp(FIM_TREINO), pd.Timestamp(FIM_VALIDACAO)
    sem = pd.Timedelta(weeks=k)
    treino = pk[(pk["data"] + sem) <= fim_tr]
    val = pk[(pk["data"] > fim_tr) & ((pk["data"] + sem) <= fim_va)]
    teste = pk[pk["data"] > fim_va]
    return treino, val, teste


tamanhos = []
for k in HORIZONTES:
    tr, va, te = dividir(adicionar_alvo(painel_feat, k, "multiclasse"), k)
    print(f"k={k}: treino={len(tr):>6} ({tr['data'].min().date()} a {tr['data'].max().date()}) | "
          f"validação={len(va):>6} | teste={len(te):>6}")
    for nome_, d in [("treino", tr), ("validação", va), ("teste", te)]:
        if len(d) == 0:
            raise ValueError(f"O conjunto de {nome_} ficou vazio para k={k}; FIM_TREINO e FIM_VALIDACAO talvez precisem mudar.")
    print("   distribuição do alvo (treino):", tr["alvo"].value_counts(normalize=True).sort_index().round(3).to_dict())
    tamanhos.append(dict(horizonte=k, treino=len(tr), validacao=len(va), teste=len(te)))
mostrar(pd.DataFrame(tamanhos), "tamanho_dos_conjuntos", indice=False)

# %% [markdown]
# ## 6. Modelos, métricas e busca de hiperparâmetros
#
# | Modelo | Papel |
# |---|---|
# | Baseline de persistência | prevê que o nível daqui a *k* semanas será igual ao atual; superá-lo é o critério mínimo de sucesso |
# | Regressão logística (com imputação e padronização) | referência linear e interpretável |
# | Random Forest | captura interações não lineares entre clima e casos e é robusto a outliers |
# | LightGBM | gradient boosting por histogramas, costuma ser o mais forte em dados tabulares e aceita valores ausentes nativamente |
#
# O LightGBM entra no lugar do `HistGradientBoostingClassifier` usado na primeira rodada, como a proposta previa (XGBoost ou LightGBM). Os três modelos usam pesos de classe balanceados (aplicados só no treino), por causa do desbalanceamento.
#
# Os hiperparâmetros vêm de um `RandomizedSearchCV` com validação temporal (`TimeSeriesSplit`, com um intervalo entre o treino e a validação de cada dobra), e o critério de escolha é o macro-F1. Na primeira rodada, vários valores escolhidos ficaram no limite da grade (C = 0,01 na regressão logística, 400 árvores no Random Forest e 300 iterações no Gradient Boosting). As grades abaixo passam desses limites, e depois da busca o notebook lista quais valores escolhidos ainda caem em uma borda.
#
# Para reduzir o custo, a busca usa uma fração dos municípios (`FRACAO_BUSCA`), sorteada com semente fixa. O treino final e a avaliação usam todos. Os resultados de cada busca ficam em `resultados/cache_busca.json`, e uma nova execução com as mesmas configurações reaproveita o que já foi feito. Apagar esse arquivo refaz as buscas.

# %%
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import (f1_score, balanced_accuracy_score, recall_score,
                             precision_score, ConfusionMatrixDisplay)
from sklearn.inspection import permutation_importance
from lightgbm import LGBMClassifier

BASELINE = "Baseline (persistência)"
MODELOS = ["Regressão logística", "Random Forest", "LightGBM"]
ESTOCASTICOS = {"Random Forest", "LightGBM"}

ESPACOS = {
    "Regressão logística": {"clf__C": [0.001, 0.003, 0.01, 0.03, 0.1, 1, 10, 100]},
    "Random Forest": {"clf__n_estimators": [200, 400, 600, 800],
                      "clf__max_depth": [8, 12, 16, 24, None],
                      "clf__min_samples_leaf": [1, 2, 5, 10, 20],
                      "clf__max_features": ["sqrt", 0.3, 0.5, 0.7]},
    "LightGBM": {"clf__n_estimators": [150, 300, 500, 800],
                 "clf__learning_rate": [0.02, 0.05, 0.1, 0.2],
                 "clf__num_leaves": [15, 31, 63, 127],
                 "clf__min_child_samples": [10, 20, 50, 100],
                 "clf__reg_lambda": [0.0, 1.0, 10.0],
                 "clf__subsample": [0.7, 1.0],
                 "clf__colsample_bytree": [0.5, 0.8, 1.0]},
}


def construir_modelo(nome, seed=0):
    if nome == "Regressão logística":
        return Pipeline([("imp", SimpleImputer(strategy="median")), ("esc", StandardScaler()),
                         ("clf", LogisticRegression(max_iter=3000, class_weight="balanced", random_state=seed))])
    if nome == "Random Forest":
        return Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("clf", RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1,
                                                        random_state=seed))])
    if nome == "LightGBM":
        # subsample_freq=1 faz o parâmetro subsample valer; o LightGBM aceita valores ausentes sem imputação
        return Pipeline([("clf", LGBMClassifier(class_weight="balanced", subsample_freq=1, n_jobs=-1,
                                                random_state=seed, verbose=-1))])
    raise ValueError(nome)


def amostrar_municipios(treino, fracao, seed=0):
    """Subconjunto dos municípios, usado só na busca de hiperparâmetros."""
    if fracao >= 1:
        return treino
    mun = np.sort(treino["geocode"].unique())
    n = max(5, int(round(len(mun) * fracao)))
    escolhidos = np.random.default_rng(seed).choice(mun, size=min(n, len(mun)), replace=False)
    return treino[treino["geocode"].isin(escolhidos)]


CACHE_BUSCA = SAIDA / "cache_busca.json"
cache_busca = json.loads(CACHE_BUSCA.read_text(encoding="utf-8")) if CACHE_BUSCA.exists() else {}


def _json_simples(o):
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))


def buscar_hiperparametros(nome, treino, k, modo):
    """Melhores hiperparâmetros (e o macro-F1 na validação cruzada), com cache em disco."""
    chave = f"{PERFIL}|{modo}|k{k}|{nome}|iter{N_ITER_BUSCA}|frac{FRACAO_BUSCA}|cv{N_SPLITS_CV}"
    if chave in cache_busca:
        c = cache_busca[chave]
        return c["params"], c["cv_macro_f1"], True
    amostra = amostrar_municipios(treino, FRACAO_BUSCA)
    n_mun = amostra["geocode"].nunique()
    cv = TimeSeriesSplit(n_splits=N_SPLITS_CV, gap=k * n_mun)   # treino sempre antes da validação
    tamanho = int(np.prod([len(v) for v in ESPACOS[nome].values()]))
    busca = RandomizedSearchCV(construir_modelo(nome), ESPACOS[nome], n_iter=min(N_ITER_BUSCA, tamanho),
                               scoring="f1_macro", cv=cv, random_state=0, n_jobs=1, refit=False)
    busca.fit(amostra[FEATURES], amostra["alvo"])
    cache_busca[chave] = {"params": busca.best_params_, "cv_macro_f1": float(busca.best_score_)}
    CACHE_BUSCA.write_text(json.dumps(cache_busca, indent=1, ensure_ascii=False, default=_json_simples), encoding="utf-8")
    return busca.best_params_, float(busca.best_score_), False


def parametros_na_borda(nome, params):
    """Hiperparâmetros escolhidos que coincidem com o menor ou o maior valor da grade (grades com 3 valores ou mais)."""
    achados = []
    for chave, valores in ESPACOS[nome].items():
        numericos = [v for v in valores if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(numericos) < 3 or chave not in params:
            continue
        v = params[chave]
        if v is None and None in valores:
            achados.append(f"{chave.replace('clf__', '')}=sem limite (maior valor da grade)")
        elif v in numericos and v in (min(numericos), max(numericos)):
            achados.append(f"{chave.replace('clf__', '')}={v} ({'menor' if v == min(numericos) else 'maior'} valor da grade)")
    return achados


def alerta(y, modo):
    """Rótulo convertido em 'alerta sim/não' (níveis altos, no modo multiclasse)."""
    y = np.asarray(y)
    return (y >= LIMIAR_ALERTA) if modo == "multiclasse" else (y == 1)


def metricas(y_true, y_pred, modo):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    a_t, a_p = alerta(y_true, modo), alerta(y_pred, modo)
    m = {
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "bal_acc": balanced_accuracy_score(y_true, y_pred),
        "recall_alerta": recall_score(a_t, a_p, zero_division=0),
        "precisao_alerta": precision_score(a_t, a_p, zero_division=0),
        "f1_alerta": f1_score(a_t, a_p, zero_division=0),
    }
    if modo == "multiclasse":
        m["mae_ordinal"] = float(np.mean(np.abs(y_true - y_pred)))
    return m


def prever_baseline(d, modo):
    nivel = d["nivel_atual"].astype(int)
    return nivel if modo == "multiclasse" else (nivel >= LIMIAR_ALERTA).astype(int)

# %% [markdown]
# ## 7. Experimentos
#
# Para cada alvo, cada horizonte *k* e cada modelo, o procedimento tem três passos:
#
# 1. busca de hiperparâmetros só no treino, com validação temporal;
# 2. treino com os melhores hiperparâmetros e medida na validação, que serve para comparar os modelos;
# 3. novo treino em treino + validação e medida única no teste. Os modelos estocásticos (Random Forest e LightGBM) se repetem com várias sementes, para mostrar a variação.
#
# O progresso é impresso a cada modelo, com o tempo gasto. Um teste rápido da instalação pode ser feito com `PERFIL = "teste"` na configuração.

# %%
def rodar_experimento(modo):
    resultados, escolhidos, cv_scores, finais, testes = [], {}, {}, {}, {}
    for k in HORIZONTES:
        pk = adicionar_alvo(painel_feat, k, modo)
        treino, val, teste = dividir(pk, k)
        tv = pd.concat([treino, val]).sort_values(["data", "geocode"])
        testes[k] = teste
        print(f"\nAlvo {modo}, horizonte k={k} semana(s)")

        for conj, d in [("validação", val), ("teste", teste)]:
            resultados.append(dict(modo=modo, horizonte=k, modelo=BASELINE, conjunto=conj, semente=None,
                                   **metricas(d["alvo"], prever_baseline(d, modo), modo)))

        for nome in MODELOS:
            t0 = time.time()
            melhores, cv_score, do_cache = buscar_hiperparametros(nome, treino, k, modo)
            escolhidos[(k, nome)], cv_scores[(k, nome)] = melhores, cv_score

            m = construir_modelo(nome, 0).set_params(**melhores).fit(treino[FEATURES], treino["alvo"])
            resultados.append(dict(modo=modo, horizonte=k, modelo=nome, conjunto="validação", semente=0,
                                   **metricas(val["alvo"], m.predict(val[FEATURES]), modo)))

            sementes = SEMENTES if nome in ESTOCASTICOS else SEMENTES[:1]
            for s in sementes:
                m = construir_modelo(nome, s).set_params(**melhores).fit(tv[FEATURES], tv["alvo"])
                pred = m.predict(teste[FEATURES])
                resultados.append(dict(modo=modo, horizonte=k, modelo=nome, conjunto="teste", semente=s,
                                       **metricas(teste["alvo"], pred, modo)))
                if s == sementes[0]:
                    finais[(k, nome)] = (m, pd.Series(pred, index=teste.index))
            origem = " (busca vinda do cache)" if do_cache else ""
            print(f"  {nome:<20} macro-F1 (CV no treino) = {cv_score:.3f} | {time.time() - t0:.0f}s{origem} | {melhores}")

    res = pd.DataFrame(resultados)
    res.to_csv(SAIDA / f"resultados_completos_{modo}.csv", index=False, encoding="utf-8-sig")
    return dict(res=res, escolhidos=escolhidos, cv=cv_scores, finais=finais, testes=testes)


EXP = {}
for modo in MODOS_ALVO:
    EXP[modo] = rodar_experimento(modo)
print(f"\nExperimentos concluídos em {(time.time() - INICIO_EXECUCAO) / 60:.1f} minutos desde o início da execução.")

# %%
# hiperparâmetros escolhidos e posição deles na grade
linhas = []
for modo, e in EXP.items():
    for (k, nome), prm in e["escolhidos"].items():
        borda = parametros_na_borda(nome, prm)
        linhas.append(dict(alvo=modo, horizonte=k, modelo=nome, macro_f1_cv=round(e["cv"][(k, nome)], 3),
                           hiperparametros=json.dumps(prm, ensure_ascii=False, default=_json_simples),
                           na_borda_da_grade="; ".join(borda) if borda else "nenhum"))
hiper = pd.DataFrame(linhas)
mostrar(hiper, "hiperparametros_escolhidos", indice=False)
n_borda = int((hiper["na_borda_da_grade"] != "nenhum").sum())
print(f"\n{n_borda} de {len(hiper)} escolhas têm algum hiperparâmetro em uma borda da grade.")

# %% [markdown]
# ## 8. Avaliação
#
# Para cada alvo saem as tabelas de validação e de teste, a variação entre sementes, o gráfico por horizonte, as matrizes de confusão do melhor modelo de cada horizonte e as métricas por ano de teste. O melhor modelo de cada horizonte é o de maior macro-F1 na validação, nunca no teste.

# %%
ORDEM = [BASELINE] + MODELOS
MELHOR = {}


def avaliar(modo):
    exp = EXP[modo]
    res = exp["res"]
    cols = [c for c in ["macro_f1", "bal_acc", "recall_alerta", "precisao_alerta", "f1_alerta", "mae_ordinal"] if c in res.columns]

    resumo = res.groupby(["horizonte", "modelo", "conjunto"])[cols].mean().round(3).reset_index()
    resumo["modelo"] = pd.Categorical(resumo["modelo"], ORDEM, ordered=True)
    resumo = resumo.sort_values(["conjunto", "horizonte", "modelo"])
    resumo.to_csv(SAIDA / f"resumo_metricas_{modo}.csv", index=False, encoding="utf-8-sig")

    print(f"\nAlvo {modo}: resultados na validação (usada para escolher o modelo)")
    mostrar(resumo[resumo["conjunto"] == "validação"].drop(columns="conjunto").set_index(["horizonte", "modelo"]))
    print(f"\nAlvo {modo}: resultados no teste (avaliação final)")
    mostrar(resumo[resumo["conjunto"] == "teste"].drop(columns="conjunto").set_index(["horizonte", "modelo"]))

    # variação entre sementes nos modelos estocásticos
    est = res[res["modelo"].isin(ESTOCASTICOS) & (res["conjunto"] == "teste")]
    if len(est):
        var = est.groupby(["horizonte", "modelo"])[cols].agg(["mean", "std"]).round(3)
        var.columns = [f"{a}_{b}" for a, b in var.columns]
        print(f"\nAlvo {modo}: média e desvio entre sementes no teste")
        mostrar(var, f"variacao_entre_sementes_{modo}")

    # desempenho no teste em função do horizonte
    te = res[res["conjunto"] == "teste"].groupby(["horizonte", "modelo"])[cols].mean().reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, met, tit in [(axes[0], "macro_f1", "Macro-F1 no teste"),
                         (axes[1], "recall_alerta", "Recall do alerta (níveis altos) no teste")]:
        for modelo in ORDEM:
            d = te[te["modelo"] == modelo].sort_values("horizonte")
            ax.plot(d["horizonte"], d[met], marker="o", label=modelo, ls="--" if modelo == BASELINE else "-")
        ax.set(title=tit, xlabel="horizonte k (semanas)", xticks=HORIZONTES, ylim=(0, 1.02))
    axes[0].legend(fontsize=8)
    plt.suptitle(f"Alvo {modo}", y=1.02)
    plt.tight_layout()
    salvar_figura(f"03_metricas_por_horizonte_{modo}")

    # melhor modelo de cada horizonte: o de maior macro-F1 na validação, nunca no teste
    val_res = res[(res["conjunto"] == "validação") & (res["modelo"].isin(MODELOS))]
    melhor = val_res.loc[val_res.groupby("horizonte")["macro_f1"].idxmax()].set_index("horizonte")["modelo"].to_dict()
    print(f"\nAlvo {modo}: melhor modelo por horizonte (pela validação):", melhor)

    rotulos = sorted(pd.concat([exp["testes"][k]["alvo"] for k in HORIZONTES]).unique())
    fig, axes = plt.subplots(1, len(HORIZONTES), figsize=(4.6 * len(HORIZONTES), 4.4), squeeze=False)
    for ax, k in zip(axes[0], HORIZONTES):
        nome = melhor[k]
        pred = exp["finais"][(k, nome)][1]
        ConfusionMatrixDisplay.from_predictions(exp["testes"][k]["alvo"], pred, labels=rotulos, normalize="true",
                                                cmap="Blues", ax=ax, colorbar=False, values_format=".2f")
        ax.set_title(f"k={k} — {nome}", fontsize=10)
        ax.grid(False)
    plt.suptitle(f"Matrizes de confusão no teste, alvo {modo} (normalizadas por classe verdadeira)", y=1.02)
    plt.tight_layout()
    salvar_figura(f"04_matrizes_confusao_{modo}")

    # resultados por ano de teste, já que os surtos variam muito de um ano para outro
    linhas = []
    for k in HORIZONTES:
        nome = melhor[k]
        pred = exp["finais"][(k, nome)][1]
        d = exp["testes"][k]
        for ano, idx in d.groupby(d["data"].dt.year).groups.items():
            sub = d.loc[idx]
            for modelo, p in [(BASELINE, prever_baseline(sub, modo)), (nome, pred.loc[idx])]:
                linhas.append(dict(horizonte=k, ano=ano, modelo=modelo, n=len(sub), **metricas(sub["alvo"], p, modo)))
    por_ano_teste = pd.DataFrame(linhas).round(3)
    print(f"\nAlvo {modo}: métricas por ano de teste")
    mostrar(por_ano_teste, f"metricas_por_ano_teste_{modo}", indice=False)
    return melhor


for modo in MODOS_ALVO:
    MELHOR[modo] = avaliar(modo)

# %% [markdown]
# ## 9. Alvo binário e alvo multiclasse
#
# A proposta previa agrupar os níveis em "alerta" e "sem alerta" caso a distribuição mostrasse pouquíssimos exemplos dos níveis altos, e o nível 3 tem menos de 1% das semanas. A comparação abaixo olha só para a detecção de alertas, que é o que os dois alvos têm em comum: no alvo multiclasse, o modelo prevê o nível e a previsão de alerta vem de nível 3 ou 4; no alvo binário, o modelo prevê o alerta diretamente. As duas versões usam o mesmo teste.

# %%
if {"multiclasse", "binario"} <= set(EXP):
    partes = []
    for modo in ("multiclasse", "binario"):
        r = EXP[modo]["res"]
        t = (r[r["conjunto"] == "teste"].groupby(["horizonte", "modelo"])[["recall_alerta", "precisao_alerta", "f1_alerta"]]
             .mean().round(3).reset_index())
        t["alvo"] = modo
        partes.append(t)
    comp = pd.concat(partes)
    comp["modelo"] = pd.Categorical(comp["modelo"], ORDEM, ordered=True)
    comp = comp.sort_values(["horizonte", "modelo", "alvo"]).reset_index(drop=True)
    print("Detecção de alertas no teste, por alvo:")
    mostrar(comp, "comparacao_alvos_deteccao_de_alerta", indice=False)

    fig, axes = plt.subplots(1, len(HORIZONTES), figsize=(4.8 * len(HORIZONTES), 4), squeeze=False, sharey=True)
    largura = 0.38
    for ax, k in zip(axes[0], HORIZONTES):
        d = comp[comp["horizonte"] == k]
        x = np.arange(len(ORDEM))
        for i, (modo, cor) in enumerate([("multiclasse", "#37474f"), ("binario", "#e53935")]):
            v = [d[(d["modelo"] == m) & (d["alvo"] == modo)]["f1_alerta"].mean() for m in ORDEM]
            ax.bar(x + (i - 0.5) * largura, v, largura, label=modo, color=cor)
        ax.set(title=f"k={k}", xticks=x, ylim=(0, 1))
        ax.set_xticklabels([m.replace(" (persistência)", "").replace("Regressão logística", "Reg. logística") for m in ORDEM],
                           rotation=25, ha="right", fontsize=8)
    axes[0, 0].set_ylabel("F1 da classe alerta")
    axes[0, 0].legend(fontsize=8)
    plt.suptitle("Detecção de alertas no teste: alvo multiclasse e alvo binário", y=1.03)
    plt.tight_layout()
    salvar_figura("05_comparacao_alvos")
else:
    print("A comparação precisa dos dois alvos em MODOS_ALVO; esta etapa foi pulada.")

# %% [markdown]
# ## 10. Circularidade do `p_rt1`
#
# O nível de alerta do InfoDengue é calculado a partir de incidência, Rt (de onde vem `p_rt1`, a probabilidade de Rt maior que 1) e temperatura. O `p_rt1` é também a variável mais importante do Random Forest. Isso levanta a dúvida de quanto do desempenho vem de o modelo reproduzir a regra do alerta, e não de prever a dinâmica da doença.
#
# Duas verificações tratam essa dúvida, ambas só com o alvo multiclasse:
#
# 1. Referência com k = 0: um Random Forest tenta recuperar o nível da própria semana usando apenas as colunas da própria semana, com e sem `p_rt1`. Um desempenho muito alto indica que o nível é quase uma função dessas colunas.
# 2. Ablação: para o melhor modelo de cada horizonte, com os hiperparâmetros já escolhidos, o treino é repetido sem `p_rt1`, sem os níveis passados (`nivel_atual`, `nivel_lag1`, `nivel_lag2`), sem os dois, e com apenas clima, sazonalidade e população. A comparação com o baseline mostra se o ganho sobrevive à retirada dessas variáveis.

# %%
if "multiclasse" not in EXP:
    print("As verificações de circularidade usam o alvo multiclasse; esta etapa foi pulada.")
else:
    # 1) referência com k = 0: nível da própria semana a partir das colunas da própria semana
    p0 = adicionar_alvo(painel_feat, 0, "multiclasse")
    tr0, va0, _ = dividir(p0, 0)
    conjuntos_k0 = {
        "todas as colunas da semana": list(base_usadas),
        "sem p_rt1": [c for c in base_usadas if c != "p_rt1"],
        "sem p_rt1 e sem incidência/casos": [c for c in base_usadas if c in ("Rt", "tempmin", "umidmax")],
    }
    linhas = []
    for rotulo, cols in conjuntos_k0.items():
        if not cols:
            continue
        m = Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("clf", RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced_subsample",
                                                     n_jobs=-1, random_state=0))]).fit(tr0[cols], tr0["alvo"])
        met = metricas(va0["alvo"], m.predict(va0[cols]), "multiclasse")
        linhas.append(dict(colunas_usadas=rotulo, n_colunas=len(cols), macro_f1_validacao=round(met["macro_f1"], 3),
                           bal_acc_validacao=round(met["bal_acc"], 3), mae_ordinal=round(met["mae_ordinal"], 3)))
    print("Reprodução do nível da própria semana (k = 0), na validação:")
    mostrar(pd.DataFrame(linhas), "circularidade_referencia_k0", indice=False)

    # 2) ablação nos horizontes de previsão
    GRUPO_PRT1 = ["p_rt1"]
    GRUPO_NIVEIS = ["nivel_atual", "nivel_lag1", "nivel_lag2"]
    so_clima = [c for c in FEATURES if c.startswith(("tempmin", "umidmax")) or c in ("sem_sin", "sem_cos", "log_pop")]
    VARIANTES = {
        "completo": FEATURES,
        "sem p_rt1": [c for c in FEATURES if c not in GRUPO_PRT1],
        "sem níveis passados": [c for c in FEATURES if c not in GRUPO_NIVEIS],
        "sem p_rt1 e sem níveis passados": [c for c in FEATURES if c not in GRUPO_PRT1 + GRUPO_NIVEIS],
        "só clima, sazonalidade e população": so_clima,
    }
    SEMENTES_ABLACAO = SEMENTES[:2]
    exp = EXP["multiclasse"]
    linhas = []
    for k in HORIZONTES:
        nome = MELHOR["multiclasse"][k]
        prm = exp["escolhidos"][(k, nome)]
        pk = adicionar_alvo(painel_feat, k, "multiclasse")
        treino, val, teste = dividir(pk, k)
        tv = pd.concat([treino, val]).sort_values(["data", "geocode"])
        print(f"\nAblação, k={k}, modelo {nome}")
        met = metricas(teste["alvo"], prever_baseline(teste, "multiclasse"), "multiclasse")
        linhas.append(dict(horizonte=k, modelo=BASELINE, variante="persistência", n_atributos=0, **met, desvio_macro_f1=0.0))
        for rotulo, cols in VARIANTES.items():
            t0 = time.time()
            sementes = SEMENTES_ABLACAO if nome in ESTOCASTICOS else SEMENTES_ABLACAO[:1]
            mets = []
            for s in sementes:
                m = construir_modelo(nome, s).set_params(**prm).fit(tv[cols], tv["alvo"])
                mets.append(metricas(teste["alvo"], m.predict(teste[cols]), "multiclasse"))
            media = pd.DataFrame(mets).mean().to_dict()
            desvio = float(pd.DataFrame(mets)["macro_f1"].std(ddof=0))
            linhas.append(dict(horizonte=k, modelo=nome, variante=rotulo, n_atributos=len(cols), **media, desvio_macro_f1=desvio))
            print(f"  {rotulo:<40} macro-F1 = {media['macro_f1']:.3f} | recall do alerta = {media['recall_alerta']:.3f} | {time.time() - t0:.0f}s")
    ablacao = pd.DataFrame(linhas)
    base_f1 = ablacao[ablacao["variante"] == "completo"].set_index("horizonte")["macro_f1"]
    ablacao["dif_macro_f1_vs_completo"] = ablacao.apply(lambda r: r["macro_f1"] - base_f1[r["horizonte"]], axis=1)
    ablacao = ablacao.round(3)
    print("\nAblação no teste (média entre sementes):")
    mostrar(ablacao, "ablacao_p_rt1", indice=False)

    fig, axes = plt.subplots(1, len(HORIZONTES), figsize=(4.8 * len(HORIZONTES), 4.2), squeeze=False, sharey=True)
    for ax, k in zip(axes[0], HORIZONTES):
        d = ablacao[(ablacao["horizonte"] == k) & (ablacao["variante"] != "persistência")]
        ax.barh(d["variante"][::-1], d["macro_f1"][::-1], color="#5c6bc0")
        pers = ablacao[(ablacao["horizonte"] == k) & (ablacao["variante"] == "persistência")]["macro_f1"].iloc[0]
        ax.axvline(pers, color="#e53935", ls="--", label="persistência")
        ax.set(title=f"k={k} — {MELHOR['multiclasse'][k]}", xlabel="macro-F1 no teste")
        ax.set_xlim(0, 1)
    axes[0, 0].legend(fontsize=8, loc="lower right")
    plt.suptitle("Ablação: macro-F1 sem p_rt1 e sem os níveis passados", y=1.03)
    plt.tight_layout()
    salvar_figura("06_ablacao_p_rt1")

# %% [markdown]
# ## 11. Importância das variáveis
#
# A importância por permutação é calculada no conjunto de teste: uma variável por vez é embaralhada e se mede a queda do macro-F1. Quanto maior a queda, mais o modelo depende da variável. Variáveis correlacionadas, como as defasagens de uma mesma série, dividem a importância entre si. A figura usa o alvo multiclasse (ou o primeiro alvo disponível) e o primeiro horizonte.

# %%
modo_imp = "multiclasse" if "multiclasse" in EXP else MODOS_ALVO[0]
K_IMP = HORIZONTES[0]
nome_imp = MELHOR[modo_imp][K_IMP]
modelo_imp = EXP[modo_imp]["finais"][(K_IMP, nome_imp)][0]
teste_imp = EXP[modo_imp]["testes"][K_IMP]
amostra = teste_imp.sample(min(5000, len(teste_imp)), random_state=0)

pi = permutation_importance(modelo_imp, amostra[FEATURES], amostra["alvo"], scoring="f1_macro",
                            n_repeats=5, random_state=0, n_jobs=1)
imp = (pd.DataFrame({"atributo": FEATURES, "queda_macro_f1": pi.importances_mean, "desvio": pi.importances_std})
       .sort_values("queda_macro_f1", ascending=False))
mostrar(imp.head(15).round(4), "importancia_variaveis_top15", indice=False)
imp.to_csv(SAIDA / "importancia_variaveis.csv", index=False, encoding="utf-8-sig")

top = imp.head(15).iloc[::-1]
plt.figure(figsize=(8, 5.5))
plt.barh(top["atributo"], top["queda_macro_f1"], xerr=top["desvio"], color="#5c6bc0")
plt.title(f"Importância por permutação — {nome_imp}, alvo {modo_imp}, k={K_IMP}")
plt.xlabel("queda do macro-F1 ao embaralhar")
plt.tight_layout()
salvar_figura("07_importancia")

# %% [markdown]
# ## 12. Números exatos para a apresentação
#
# A célula abaixo imprime os valores que, nos gráficos, só dá para ler de forma aproximada: a distribuição exata do alvo, o tamanho e as classes de cada conjunto e a localização dos valores ausentes de clima. A saída serve de fonte para os slides e para o roteiro, e também vai para o log e para os CSVs.

# %%
print("Distribuição exata do alvo (todos os dados):")
dist = bruto["nivel"].value_counts().sort_index().to_frame("semanas")
dist["pct"] = (100 * dist["semanas"] / dist["semanas"].sum()).round(2)
mostrar(dist, "distribuicao_exata_do_alvo")

print("\nTamanho dos conjuntos e classes do alvo multiclasse, por horizonte:")
linhas = []
for k in HORIZONTES:
    tr, va, te = dividir(adicionar_alvo(painel_feat, k, "multiclasse"), k)
    print(f"\nk={k}: treino={len(tr)} | validação={len(va)} | teste={len(te)}")
    classes = pd.DataFrame({"treino": tr["alvo"].value_counts(), "validação": va["alvo"].value_counts(),
                            "teste": te["alvo"].value_counts()}).sort_index().fillna(0).astype(int)
    print(classes.to_string())
    for nivel_, r in classes.iterrows():
        linhas.append(dict(horizonte=k, nivel=nivel_, **r.to_dict()))
pd.DataFrame(linhas).to_csv(SAIDA / "classes_por_conjunto.csv", index=False, encoding="utf-8-sig")

print("\nAusentes de clima (tempmin):")
ausentes_ano = bruto.assign(ano=bruto["data"].dt.year).groupby("ano")["tempmin"].apply(lambda s: s.isna().mean()).round(3)
print("Proporção de ausentes por ano:")
print(ausentes_ano.to_string())
ausentes_ano.to_csv(SAIDA / "ausentes_tempmin_por_ano.csv", encoding="utf-8-sig")
print("Municípios com pelo menos uma semana sem tempmin:", bruto.loc[bruto["tempmin"].isna(), "geocode"].nunique())

# %% [markdown]
# ## 13. Resumo e arquivos gerados
#
# A última célula lista os arquivos produzidos, grava o log e reúne tabelas e figuras em `saidas_projeto.zip`, dentro da pasta do projeto. No Colab, o arquivo também é oferecido para download.

# %%
print(f"Execução concluída em {(time.time() - INICIO_EXECUCAO) / 60:.1f} minutos (perfil '{PERFIL}').")
print("\nHiperparâmetros escolhidos:")
for modo, e in EXP.items():
    for (k, nome), prm in e["escolhidos"].items():
        print(f"  alvo={modo} | k={k} | {nome}: {prm}")

LOG.flush()
arquivos = sorted(p for pasta in (SAIDA, FIGS) for p in pasta.rglob("*") if p.is_file())
ZIP = BASE / "saidas_projeto.zip"
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for p in arquivos:
        z.write(p, p.relative_to(BASE))
print("\nArquivos gerados em", BASE.resolve())
for p in arquivos:
    print(" -", p.relative_to(BASE))
print(f"\nTudo reunido em {ZIP.resolve()} ({ZIP.stat().st_size / 1e6:.1f} MB)")

try:
    from google.colab import files
    files.download(str(ZIP))
except ImportError:
    pass

# %% [markdown]
# ### Perguntas para a discussão do relatório
#
# - Algum modelo supera o baseline de persistência em macro-F1 e, principalmente, no recall dos níveis altos? Em quais horizontes?
# - Como o desempenho cai com o horizonte *k*, e o que isso significa para o uso prático (antecedência útil para o controle do vetor)?
# - Os erros ficam entre níveis vizinhos, que são pouco graves, ou há saltos grandes? As matrizes de confusão e o erro ordinal mostram isso.
# - O desempenho é estável entre os anos de teste, ou depende de ter havido (ou não) um ano epidêmico?
# - O alvo binário detecta alertas melhor do que o multiclasse, ou a diferença cabe na variação entre sementes?
# - O ganho sobre a persistência sobrevive à retirada do `p_rt1` e dos níveis passados? O que o clima sozinho consegue prever?
# - Quais variáveis o modelo mais usa, e isso faz sentido epidemiologicamente (casos recentes, Rt, temperatura, umidade)?
# - Limitações: subnotificação e atraso de notificação, poucas amostras dos níveis altos, alvo derivado de regras do próprio InfoDengue (e não um desfecho clínico observado) e municípios pequenos com séries esparsas.
