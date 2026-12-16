# %% [markdown]
# # Paso 3 · El Niño 2023-2024: ¿qué predijo el modelo EGC y qué pasó en Colombia?
#
# Microeconomía II · UNAL · 2026-II · Grupo 10
#
# **Qué hace este script.**
# 1. Lee el PIB real por actividad del DANE (Cuadro 1 y Cuadro 2 para separar Electricidad, Sección D).
# 2. Lee los resultados del modelo EGC del Paso 2 (AGRO transable vs. AGRO no transable).
# 3. Lee el IPC mensual de Alimentos y Electricidad (2022-2024) y calcula su variación acumulada.
# 4. Revisa los subsectores del agro (Cuadro 3: café y ganadería) para explicar la brecha.
# 5. Genera la gráfica preliminar de dos paneles para el avance oral y la guarda en `figuras/`.

# %% Librerías y rutas
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import openpyxl
import matplotlib.pyplot as plt

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)


def carpeta_datos() -> Path:
    try:
        inicio = [Path(__file__).resolve().parent]
    except NameError:
        inicio = []
    inicio.append(Path.cwd())
    for base in inicio:
        for p in [base, *base.parents]:
            if (p / "datos").is_dir():
                return p / "datos"
    raise FileNotFoundError("No encuentro la carpeta 'datos'. Abra la carpeta del proyecto en Positron.")


DATOS = carpeta_datos()
FIGURAS = DATOS.parent / "figuras"
FIGURAS.mkdir(exist_ok=True)

# %% 1. Leer PIB trimestral del DANE (Cuadro 1 y Cuadro 2 para separar Electricidad)
def leer_pib_anual(ruta: Path, hoja: str, fila_ini: int, fila_fin: int, col_cod: int, col_nom: int) -> pd.DataFrame:
    wb = openpyxl.load_workbook(ruta, read_only=True, data_only=True)
    filas = [list(r) for r in wb[hoja].iter_rows(values_only=True)]
    anios, actual = [], None
    for y, q in zip(filas[11], filas[12]):
        if y is not None and str(y).strip()[:4].isdigit():
            actual = str(y).strip()[:4]
        anios.append(actual if q in ("I", "II", "III", "IV") else None)
    datos = {}
    for f in filas[fila_ini:fila_fin]:
        cod = str(f[col_cod] or f[0] or "").strip()
        nom = str(f[col_nom] or "").strip()
        if not nom or nom == "None":
            continue
        serie = {}
        for i, v in enumerate(f):
            if anios[i] and isinstance(v, (int, float)):
                serie.setdefault(anios[i], []).append(v)
        datos[(cod, nom)] = {a: sum(v) for a, v in serie.items() if len(v) == 4}
    return pd.DataFrame(datos).T


ruta_pib = DATOS / "dane_pib" / "anex-ProduccionConstantes-IIItrim2026.xlsx"
c1 = leer_pib_anual(ruta_pib, "Cuadro 1", 14, 29, 1, 2)
c2 = leer_pib_anual(ruta_pib, "Cuadro 2", 14, 52, 2, 3)


def tomar_fila(df: pd.DataFrame, codigo: str) -> pd.Series:
    for idx in df.index:
        if idx[0] == codigo:
            return df.loc[idx]
    raise KeyError(f"No encontré el código {codigo}")


agro = tomar_fila(c1, "A")
mina = tomar_fila(c1, "B")
ind = tomar_fila(c1, "C")
elec = tomar_fila(c2, "D")  # Sección D: Suministro de electricidad, gas, vapor y aire acondicionado
total_va = [c1.loc[idx] for idx in c1.index if "Valor agregado" in idx[1]][0]
serv = total_va - agro - mina - ind - elec

pib_sec = pd.DataFrame({
    "AGRO": agro, "MIN": mina, "IND": ind, "ELEC": elec, "SERV": serv, "TOTAL": total_va
})

# Crecimiento anual 2022-2024 y acumulado 2022 -> 2024 (periodo completo de El Niño 2023-2024)
crec_anual = 100 * (pib_sec / pib_sec.shift(1) - 1)
print("=== CRECIMIENTO ANUAL PIB REAL (%) ===")
print(crec_anual.loc[["2022", "2023", "2024"]].round(1))

ini, fin = "2022", "2024"
crec_acum = 100 * (pib_sec.loc[fin] / pib_sec.loc[ini] - 1)
relativo_dane = (crec_acum - crec_acum["TOTAL"]).drop("TOTAL")
print(f"\n=== DANE {ini} -> {fin} (acumulado y relativo al total) ===")
print(pd.DataFrame({"crec real %": crec_acum.drop("TOTAL"), "menos total (pp)": relativo_dane}).round(1))

# %% 2. Comparar Modelo EGC (ambos supuestos de AGRO) vs. Datos DANE
mod_tr = pd.read_csv(DATOS / "resultado_nino_agro_transable.csv", index_col=0, encoding="utf-8-sig")
mod_nt = pd.read_csv(DATOS / "resultado_nino_agro_no_transable.csv", index_col=0, encoding="utf-8-sig")

comp = pd.DataFrame({
    "EGC (AGRO transable)": mod_tr["VA rel (pp)"],
    "EGC (AGRO no transable)": mod_nt["VA rel (pp)"],
    f"DANE {ini}-{fin}": relativo_dane.round(1),
})
print("\n=== COMPARACIÓN TEORÍA VS. DATOS (pp respecto al total) ===")
print(comp.round(1))
comp.to_csv(DATOS / "comparacion_nino_modelo_datos.csv", encoding="utf-8-sig")

# %% 3. Leer IPC mensual (Alimentos y Electricidad, 2022-2024)
ruta_ipc = DATOS / "ipc_2022_2024_mensual.xlsx"
if not ruta_ipc.exists():
    ruta_ipc = DATOS / "IPC (2022-2024) MENSUAÑ.xlsx"

raw_ipc = pd.read_excel(ruta_ipc, sheet_name=0, header=None)
fechas = pd.date_range("2022-01-01", "2024-12-01", freq="MS")
ipc = pd.DataFrame({
    "Alimentos": pd.to_numeric(raw_ipc.iloc[8, 1:37].values),
    "Electricidad": pd.to_numeric(raw_ipc.iloc[9, 1:37].values),
}, index=fechas)

# Variación acumulada en ventana crítica de El Niño (julio 2023 - junio 2024)
nino = ipc.loc["2023-07":"2024-06"]
acum_al = 100 * ((1 + nino["Alimentos"] / 100).prod() - 1)
acum_el = 100 * ((1 + nino["Electricidad"] / 100).prod() - 1)
print("\n=== IPC ACUMULADO VENTANA EL NIÑO (Jul 2023 - Jun 2024) ===")
print(f"Alimentos:    {acum_al:+.2f}%  | Predicción EGC precio rel (no transable): {mod_nt.loc['AGRO', 'precio rel %']:+.1f}%")
print(f"Electricidad: {acum_el:+.2f}%  | Predicción EGC precio rel (no transable): {mod_nt.loc['ELEC', 'precio rel %']:+.1f}%")

# %% 4. Pista de la brecha: subsectores del agro (Cuadro 3 del PIB)
c3 = leer_pib_anual(ruta_pib, "Cuadro 3", 14, 20, 2, 3)
c3_crec = 100 * (c3.T / c3.T.shift(1) - 1)
c3_crec.columns = [f"{cod} | {nom[:28]}" for cod, nom in c3.index]
print("\n=== SUBSECTORES AGRO (CRECIMIENTO ANUAL %) ===")
print(c3_crec.loc[["2022", "2023", "2024"]].round(1))

# %% 5. Gráfica preliminar de dos paneles para el avance oral
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=200)

# --- Panel A: Modelo EGC vs. DANE (desempeño relativo en pp) ---
nombres = {"AGRO": "Agro", "MIN": "Minería", "IND": "Industria", "ELEC": "Electricidad", "SERV": "Servicios"}
x = np.arange(len(comp))
w = 0.26

b1 = ax1.bar(x - w, comp["EGC (AGRO transable)"], w, color="#8FB3E2", label="EGC: Agro transable")
b2 = ax1.bar(x, comp["EGC (AGRO no transable)"], w, color="#2A5FA8", label="EGC: Agro no transable")
b3 = ax1.bar(x + w, comp[f"DANE {ini}-{fin}"], w, color="#007D4A", label=f"DANE {ini}-{fin}")

ax1.axhline(0, color="#555555", linewidth=0.8)
ax1.set_xticks(x, [nombres[s] for s in comp.index])
ax1.set_ylabel("Crecimiento del sector menos total (pp)")
ax1.set_title("A. PIB real relativo: Modelo EGC vs. DANE (2022–2024)", fontsize=10, fontweight="bold", pad=12)
for barras in (b1, b2, b3):
    for b in barras:
        v = b.get_height()
        ax1.annotate(f"{v:+.1f}", (b.get_x() + b.get_width() / 2, v),
                     xytext=(0, 3 if v >= 0 else -10), textcoords="offset points",
                     ha="center", fontsize=7.5, color="#222222")
for lado in ("top", "right"):
    ax1.spines[lado].set_visible(False)
ax1.grid(axis="y", color="#e5e5e5", linewidth=0.6)
ax1.set_axisbelow(True)
ax1.set_ylim(-9.2, 7.6)
ax1.legend(frameon=False, fontsize=8.5, loc="upper right")

# --- Panel B: IPC mensual de Alimentos y Electricidad (2022-2024) ---
ax2.axvspan(pd.Timestamp("2023-07-01"), pd.Timestamp("2024-06-01"),
            color="#FFF2CC", alpha=0.8, label="Ventana El Niño (jul 23–jun 24)")
ax2.plot(ipc.index, ipc["Electricidad"], color="#C0392B", lw=2.0, marker="o", ms=3, label="IPC Electricidad (var. mensual %)")
ax2.plot(ipc.index, ipc["Alimentos"], color="#1E8449", lw=2.0, marker="s", ms=3, label="IPC Alimentos (var. mensual %)")
ax2.axhline(0, color="#555555", linewidth=0.8)
ax2.set_ylabel("Variación mensual del IPC (%)")
ax2.set_title("B. Inflación mensual: Alimentos vs. Electricidad (DANE)", fontsize=10, fontweight="bold", pad=12)
for lado in ("top", "right"):
    ax2.spines[lado].set_visible(False)
ax2.grid(axis="y", color="#e5e5e5", linewidth=0.6)
ax2.set_axisbelow(True)
ax2.set_ylim(-2.8, 7.0)
ax2.tick_params(axis="x", rotation=30, labelsize=8)
ax2.legend(frameon=False, fontsize=8.5, loc="lower left")

fig.tight_layout()
salida = FIGURAS / "elnino_avance_preliminar.png"
fig.savefig(salida, bbox_inches="tight")
print(f"\nFigura guardada en: {salida}")