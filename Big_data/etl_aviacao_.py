import os
import re
import sqlite3
import time
import matplotlib.pyplot as plt
import pandas as pd
import requests

print("=" * 66)
print("   PROJETO A2 - PIPELINE ETL")
print("=" * 66 + "\n")

# Descobre onde o script está rodando para garantir que os arquivos sejam achados sem erro
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
csv_path = os.path.join(BASE_DIR, "AviationData.csv")
db_path = os.path.join(BASE_DIR, "banco_aeronaves.db")

# ------------------------------------------------------------------
# 1. EXTRAÇÃO E LIMPEZA DA FONTE 1 (CSV)
# ------------------------------------------------------------------
print("[1/4] Extraindo e limpando Fonte 1 (CSV)...")
df_csv = pd.read_csv(csv_path, encoding="latin1", low_memory=False)

# Removemos linhas cruciais vazias e padronizamos o nome dos fabricantes para maiúsculo
df_csv = df_csv.dropna(
    subset=["Event.Date", "Make", "Latitude", "Longitude"]
).copy()
df_csv["Make"] = df_csv["Make"].astype(str).str.upper().str.strip()


def converter_coordenada(val):
  """Transforma coordenadas malucas do NTSB (DMS) ou decimais

  em graus decimais limpos que o mapa/sistema entenda.
  """
  if pd.isna(val):
    return None
  s = str(val).strip().upper()
  try:
    num = float(s)
    return round(num, 5) if -180 <= num <= 180 else None
  except ValueError:
    pass

  # Tenta capturar o padrão DMS (Graus/Minutos/Segundos com N/S/E/W)
  m = re.match(r"^(\d+)([NSEW])$", s)
  if not m:
    return None

  digitos, hemisferio = m.groups()
  if len(digitos) == 6:
    graus, min_, seg = int(digitos[0:2]), int(digitos[2:4]), int(digitos[4:6])
  elif len(digitos) == 7:
    graus, min_, seg = int(digitos[0:3]), int(digitos[3:5]), int(digitos[5:7])
  else:
    return None

  if min_ >= 60 or seg >= 60:
    return None

  decimal = graus + (min_ / 60.0) + (seg / 3600.0)
  if hemisferio in ("S", "W"):
    decimal = -decimal

  return round(decimal, 5) if -180 <= decimal <= 180 else None


# Aplica a conversão de coordenadas e extrai o ano do acidente
df_csv["Lat_Dec"] = df_csv["Latitude"].apply(converter_coordenada)
df_csv["Lon_Dec"] = df_csv["Longitude"].apply(converter_coordenada)
df_csv["Year"] = pd.to_datetime(df_csv["Event.Date"], errors="coerce").dt.year

# Filtramos ocorrências de 2020 para cá que tenham coordenadas válidas (amostra de 25 para rodar rápido)
df_amostra = (
    df_csv[
        (df_csv["Year"] >= 2020)
        & df_csv["Lat_Dec"].notna()
        & df_csv["Lon_Dec"].notna()
    ]
    .head(25)
    .copy()
)
print(f"       -> {len(df_amostra)} registros extraídos da Fonte 1.\n")

# ------------------------------------------------------------------
# 2. EXTRAÇÃO DA FONTE 2 (API NASA POWER)
# ------------------------------------------------------------------
print("[2/4] Extraindo Fonte 2 (API NASA POWER / Clima)...")
registros_api = []
erros_api = 0

for _, row in df_amostra.iterrows():
  event_id, data_nasa = row["Event.Id"], str(row["Event.Date"]).replace("-", "")
  url = "https://power.larc.nasa.gov/api/temporal/daily/point"
  params = {
      "parameters": "T2M_MAX,WS10M_MAX,PRECTOTCORR",
      "community": "AG",
      "longitude": row["Lon_Dec"],
      "latitude": row["Lat_Dec"],
      "start": data_nasa,
      "end": data_nasa,
      "format": "JSON",
  }

  temp_max, chuva, vento = None, None, None
  try:
    if not url:
      raise ValueError("URL da API não informada.")

    # Tenta buscar os dados climáticos reais da API da NASA
    resp = requests.get(url, params=params, timeout=10)
    resp.raise_for_status()  # Lança erro se o status HTTP for 4xx ou 5xx

    p = resp.json().get("properties", {}).get("parameter", {})
    t = p.get("T2M_MAX", {}).get(data_nasa, -999)
    c = p.get("PRECTOTCORR", {}).get(data_nasa, -999)
    w = p.get("WS10M_MAX", {}).get(data_nasa, -999)

    temp_max = round(float(t), 1) if t is not None and t != -999 else None
    chuva = round(float(c), 1) if c is not None and c != -999 else None
    vento = round(float(w) * 3.6, 1) if w is not None and w != -999 else None

  except requests.exceptions.RequestException as e:
    erros_api += 1
    print(f"       [ERRO API] Falha de conexão/requisição no evento {event_id}: {e}")
  except Exception as e:
    erros_api += 1
    print(f"       [ERRO API] Falha ao processar dados no evento {event_id}: {e}")

  registros_api.append({
      "Event.Id": event_id,
      "Temp_Max_C": temp_max,
      "Precipitacao_mm": chuva,
      "Vento_Max_kmh": vento,
  })
  time.sleep(0.1)  # Uma pausinha leve para respeitar a API

df_api = pd.DataFrame(registros_api)
validos_api = df_api["Vento_Max_kmh"].notna().sum()
print(
    f"       -> {validos_api} registros climáticos reais obtidos"
    f" ({erros_api} falhas na API).\n"
)

# ------------------------------------------------------------------
# 3. EXTRAÇÃO DA FONTE 3 (SQLITE) E MERGE
# ------------------------------------------------------------------
print("[3/4] Extraindo SQLite e combinando as 3 fontes...")
# Abre a conexão com o banco local de forma segura (fecha sozinho depois)
with sqlite3.connect(db_path) as conn:
  df_sqlite = pd.read_sql("SELECT * FROM fabricantes_info", conn)

# Junta a base de acidentes com o clima (API) e depois com as infos do banco relacional (SQLite)
df_final = (
    df_amostra.merge(df_api, on="Event.Id", how="left")
    .merge(df_sqlite, on="Make", how="left")
)

# Trata valores que venham a ficar vazios após o cruzamento das tabelas
df_final["Pais_Origem"] = df_final.get("Pais_Origem", pd.Series()).fillna(
    "Não Mapeado"
)
df_final["Porte_Fabricante"] = df_final["Porte_Fabricante"].fillna(
    "Outros / Experimental"
)

col_frota = (
    "Frota_Ativa_Estimada"
    if "Frota_Ativa_Estimada" in df_final.columns
    else "Frota_Ativa"
)
if col_frota not in df_final.columns:
  df_final[col_frota] = 1000
df_final[col_frota] = df_final[col_frota].fillna(1000)

# Seleciona apenas o que importa para o relatório final e exporta em CSV
colunas_finais = [
    "Event.Id",
    "Event.Date",
    "Location",
    "Country",
    "Make",
    "Model",
    "Injury.Severity",
    "Total.Fatal.Injuries",
    "Weather.Condition",
    "Temp_Max_C",
    "Precipitacao_mm",
    "Vento_Max_kmh",
    "Pais_Origem",
    "Porte_Fabricante",
    col_frota,
]
df_export = df_final[[c for c in colunas_finais if c in df_final.columns]].copy()
df_export.to_csv(
    os.path.join(BASE_DIR, "resultado_consolidado_a2.csv"),
    index=False,
    encoding="utf-8-sig",
)

print("\n--- PRÉVIA DOS DADOS COMBINADOS ---")
print(
    df_export[[
        "Event.Date",
        "Make",
        "Temp_Max_C",
        "Vento_Max_kmh",
        "Porte_Fabricante",
    ]]
    .head(10)
    .to_string(index=False)
)

# ------------------------------------------------------------------
# 4. GERAÇÃO DE GRÁFICOS
# ------------------------------------------------------------------
print("\n[4/4] Gerando gráficos estatísticos...")

# Gráfico 1: Um panorama simples de ocorrências por fabricante
plt.figure(figsize=(10, 5))
df_export["Make"].value_counts().plot(
    kind="bar", color="#1f4e78", edgecolor="black"
)
plt.title("Ocorrências Aeronáuticas por Fabricante", fontsize=12, fontweight="bold")
plt.xlabel("Fabricante (Make)")
plt.ylabel("Quantidade")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(BASE_DIR, "grafico_1_fabricantes.png"), dpi=150)
plt.close()

# Gráfico 2: Cruzando Vento e Temperatura em um gráfico de dois eixos bem limpo
df_clima = df_export.dropna(subset=["Temp_Max_C", "Vento_Max_kmh"])
if not df_clima.empty:
  fig, ax1 = plt.subplots(figsize=(12, 6))

  # Eixo esquerdo: Velocidade do Vento
  ax1.plot(
      df_clima["Event.Date"],
      df_clima["Vento_Max_kmh"],
      color="#d97724",
      marker="o",
      lw=2,
      label="Vento (km/h)",
  )
  ax1.set_xlabel("Data do Evento", fontweight="bold", color="#444")
  ax1.set_ylabel("Vento Máximo (km/h)", color="#d97724", fontweight="bold")
  ax1.tick_params(axis="y", labelcolor="#d97724")
  plt.xticks(rotation=45, ha="right", fontsize=9)

  # Eixo direito: Temperatura Máxima
  ax2 = ax1.twinx()
  ax2.plot(
      df_clima["Event.Date"],
      df_clima["Temp_Max_C"],
      color="#1f4e78",
      marker="s",
      lw=2,
      ls="--",
      label="Temp (°C)",
  )
  ax2.set_ylabel("Temperatura Máxima (°C)", color="#1f4e78", fontweight="bold")
  ax2.tick_params(axis="y", labelcolor="#1f4e78")

  # Joga setinhas visuais apenas se houver uma variação brusca de temperatura (>= 2°C)
  for i, diff in enumerate(df_clima["Temp_Max_C"].diff()):
    if pd.notna(diff) and abs(diff) >= 2.0:
      seta, cor = ("▲", "#d9534f") if diff > 0 else ("▼", "#5cb85c")
      ax2.annotate(
          f"{seta} {abs(diff):.1f}°C",
          (
              df_clima["Event.Date"].iloc[i],
              df_clima["Temp_Max_C"].iloc[i],
          ),
          textcoords="offset points",
          xytext=(0, 8),
          ha="center",
          fontsize=8,
          fontweight="bold",
          color=cor,
      )

  # Deixa o layout esteticamente agradável
  ax1.spines["top"].visible = False
  ax2.spines["top"].visible = False
  ax1.grid(True, ls=":", alpha=0.4)
  plt.title(
      "Variação Climática no Dia do Acidente (NASA POWER)",
      fontsize=13,
      fontweight="bold",
      pad=15,
  )

  fig.tight_layout()
  plt.savefig(
      os.path.join(BASE_DIR, "grafico_2_vento_api.png"), dpi=300, bbox_inches="tight"
  )
  plt.close()
else:
  print("       [AVISO] Gráfico 2 não gerado: nenhum dado climático retornado pela API.")

print("\n" + "=" * 66)
print("   EXECUÇÃO FINALIZADA!")
print("   Arquivos gerados:")
print("   - resultado_consolidado_a2.csv")
print("   - grafico_1_fabricantes.png")
if not df_clima.empty:
  print("   - grafico_2_vento_api.png")
print("=" * 66)