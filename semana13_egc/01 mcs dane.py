# %% [markdown]
# # Semana 13 · Paso 1: de la Matriz de Contabilidad Social del DANE a una MCS de 4 sectores
#
# Microeconomía II · UNAL · 2026-II · Prof. Hernando Hernández Lasso
#
# **Qué hace este script.** Lee la Matriz de Contabilidad Social (MCS) que publica el DANE
# (68 actividades económicas), la agrega a pocos sectores y guarda una MCS pequeña,
# cuadrada y balanceada en `datos/mcs_agregada_<año>.csv`.
#
# **Idea clave.** Una MCS es la contabilidad de un país escrita como una matriz:
# cada FILA es una cuenta que RECIBE plata y cada COLUMNA es una cuenta que la GASTA.
# Como todo peso que alguien gasta es un peso que alguien recibe, la suma de cada fila
# es igual a la suma de su columna. Esa es la única regla de una MCS.
#
# **Fuente.** DANE, Cuentas Nacionales, base 2015:
# - MCS 2015: https://www.dane.gov.co/files/investigaciones/pib/especiales/matriz_contabilidad-2015.xls
#   (convertida a .xlsx; el original .xls se lee con el paquete `xlrd` o se abre y se guarda como .xlsx en Excel)
# - MCS 2021: https://www.dane.gov.co/files/operaciones/MCS/anex-MCS-2021.xlsx
#
# Cifras en miles de millones de pesos corrientes.

# %% Librerías y rutas
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)
import openpyxl


def carpeta_datos() -> Path:
    """Busca la carpeta `datos/` subiendo desde este archivo o desde el directorio de trabajo."""
    try:
        inicio = [Path(__file__).resolve().parent]
    except NameError:  # cuando se ejecuta celda por celda en Positron
        inicio = []
    inicio.append(Path.cwd())
    for base in inicio:
        for p in [base, *base.parents]:
            if (p / "datos").is_dir():
                return p / "datos"
    raise FileNotFoundError("No encuentro la carpeta 'datos'. Abra la carpeta 'Laboratorio' en Positron.")


DATOS = carpeta_datos()

# %% [markdown]
# ## 1. ¿Cómo agrupar 68 actividades?
#
# Cada actividad del DANE trae un código. Los agrupamos en cuatro sectores que coinciden con
# las secciones del PIB del DANE, para poder comparar el modelo con los datos:
#
# | Sector | Qué incluye | ¿Se comercia con el mundo? |
# |---|---|---|
# | AGRO | agricultura, café, ganadería, silvicultura, pesca | sí (transable) |
# | MIN  | carbón, petróleo y gas, minerales, otras minas | sí (transable) |
# | IND  | industria manufacturera (incluye la refinación) | sí (transable) |
# | SERV | electricidad, agua, construcción, comercio, transporte, servicios, gobierno | no (no transable) |
#
# **Para su proyecto:** cambie este diccionario. Por ejemplo, para estudiar la bonanza
# cafetera separe el café (`"003"` y `"029"`) en un sector propio `"CAFE"`.

# %% Diccionario de agregación (código DANE -> sector)
AGRO = ["A0101", "003", "A0102", "A02", "A03"]
MIN = ["017", "018", "019", "020", "021; 022"]
IND = ["023; 024; 025", "026", "027", "028; 032; 035", "029", "030; 031", "033", "034",
       "036", "037", "038", "039", "040", "041", "043; 044", "045; 046", "047", "048",
       "049", "050; 051", "052", "053; 057", "054", "055", "056"]
ELEC = ["058; 059; 060"]  # Energía eléctrica separada de SERV

SECTORES = ["AGRO", "MIN", "IND", "ELEC", "SERV"]
TRANSABLE = {"AGRO": True, "MIN": True, "IND": True, "ELEC": False, "SERV": False}


def sector_de(codigo: str) -> str:
    c = str(codigo).strip()
    if c == "17":
        c = "017"
    if c in AGRO:
        return "AGRO"
    if c in MIN:
        return "MIN"
    if c in IND:
        return "IND"
    if c in ELEC:
        return "ELEC"
    return "SERV"


# %% [markdown]
# ## 2. Lectores de los archivos del DANE
#
# Los cuadros del DANE de 2015 y de 2021 tienen formatos distintos, así que hay un lector
# para cada año. Ambos devuelven lo mismo: un diccionario con los flujos que necesitamos.
#
# Una decisión importante: el **ingreso mixto** (lo que gana quien trabaja por cuenta propia)
# mezcla salario y ganancia. Lo repartimos entre trabajo y capital con la misma proporción
# que tiene el resto de la economía.

# %% Utilidades
def _num(v) -> float:
    return float(v) if isinstance(v, (int, float)) else 0.0


def _leer(ruta: Path, hoja: str):
    wb = openpyxl.load_workbook(ruta, read_only=True, data_only=True)
    filas = [list(r) for r in wb[hoja].iter_rows(values_only=True)]
    ancho = max(len(r) for r in filas)
    return [r + [None] * (ancho - len(r)) for r in filas]


def _vacio(sectores):
    return {
        "Z": pd.DataFrame(0.0, index=sectores, columns=sectores),  # consumo intermedio nacional
        "W": pd.Series(0.0, index=sectores),       # remuneración de asalariados
        "B2": pd.Series(0.0, index=sectores),      # excedente bruto de explotación
        "B3": pd.Series(0.0, index=sectores),      # ingreso mixto
        "TAX": pd.Series(0.0, index=sectores),     # impuestos netos pagados por cada actividad
        "M": pd.Series(0.0, index=sectores),       # insumos importados
        "FD": pd.Series(0.0, index=sectores),      # demanda final interna (hogares+gobierno+inversión) de origen nacional
        "E": pd.Series(0.0, index=sectores),       # exportaciones
        "X": pd.Series(0.0, index=sectores),       # producción total
        "IMfd": 0.0,                               # demanda final importada
        "TAXfd": 0.0,                              # impuestos a los productos de la demanda final
        "TAXrm": 0.0,                              # impuestos a las exportaciones
    }


# %% Lector MCS 2015 (Cuadro 3: "Matriz de contabilidad social, actividad por actividad, ampliada")
def leer_mcs_2015(ruta: Path) -> dict:
    f = _leer(ruta, "Cuadro 3")
    enc = [str(x).strip() if x is not None else "" for x in f[7]]
    col_act = list(range(11, 79))                  # 68 actividades
    cod_act = [enc[c] for c in col_act]
    sec_col = [sector_de(c) for c in cod_act]
    col_fd = [6, 7, 8, 9, 10, 79]                  # SNF, SF, ISFLSH, Hogares, Gobierno, Cuenta de capital
    col_rm, col_tot = 80, 81
    fil_dom = list(range(29, 97))                  # filas 30-97: demanda de origen nacional por actividad
    fil_imp = list(range(101, 169))                # filas 102-169: demanda de origen importado
    fil_tax = [17, 18, 20, 21, 22, 24]             # D29, D39, D214, D211, D212, D31
    d = _vacio(SECTORES)
    for j, c in enumerate(col_act):
        s = sec_col[j]
        d["W"][s] += _num(f[9][c])
        d["B3"][s] += _num(f[10][c])
        d["B2"][s] += _num(f[11][c])
        d["TAX"][s] += sum(_num(f[r][c]) for r in fil_tax)
        d["M"][s] += sum(_num(f[r][c]) for r in fil_imp)
        d["X"][s] += _num(f[172][c])
        for i, r in enumerate(fil_dom):
            d["Z"].loc[sector_de(f[r][2]), s] += _num(f[r][c])
    for r in fil_dom:
        s = sector_de(f[r][2])
        d["FD"][s] += sum(_num(f[r][c]) for c in col_fd)
        d["E"][s] += _num(f[r][col_rm])
    # Compras de no residentes en Colombia (turismo receptivo): son exportaciones de servicios
    d["FD"]["SERV"] += sum(_num(f[97][c]) for c in col_fd)
    d["E"]["SERV"] += _num(f[97][col_rm])
    # Demanda final importada (incluye compras de residentes en el exterior, fila 170)
    d["IMfd"] = sum(_num(f[r][c]) for r in fil_imp for c in col_fd) + sum(_num(f[169][c]) for c in col_fd)
    d["TAXfd"] = sum(_num(f[r][c]) for r in fil_tax for c in col_fd)
    d["TAXrm"] = sum(_num(f[r][col_rm]) for r in fil_tax + [23])
    d["anio"] = 2015
    return d


# %% Lector MCS 2021 (Cuadro 5 "ampliada" + Cuadro 2 "macro")
def leer_mcs_2021(ruta: Path, reparto_b3: pd.Series | None = None) -> dict:
    f = _leer(ruta, "Cuadro 5")
    enc = [str(x).strip() if x is not None else "" for x in f[9]]
    col_act = list(range(4, 72))
    sec_col = [sector_de(enc[c]) for c in col_act]
    col_fd = [75, 76, 77, 78, 79, 80]
    col_rm = 81
    fil_dom = list(range(11, 79))
    d = _vacio(SECTORES)
    for j, c in enumerate(col_act):
        s = sec_col[j]
        d["W"][s] += _num(f[80][c])
        excedente = _num(f[81][c])                 # en 2021 viene B2 + B3 juntos
        d["B2"][s] += excedente
        d["TAX"][s] += _num(f[86][c])
        d["M"][s] += _num(f[88][c])
        d["X"][s] += _num(f[89][c])
        for r in fil_dom:
            d["Z"].loc[sector_de(f[r][2]), s] += _num(f[r][c])
    for r in fil_dom:
        s = sector_de(f[r][2])
        d["FD"][s] += sum(_num(f[r][c]) for c in col_fd)
        d["E"][s] += _num(f[r][col_rm])
    d["FD"]["SERV"] += sum(_num(f[79][c]) for c in col_fd)
    d["E"]["SERV"] += _num(f[79][col_rm])
    # Separar el ingreso mixto con la proporción B3/(B2+B3) de cada sector en 2015
    if reparto_b3 is not None:
        d["B3"] = d["B2"] * reparto_b3
        d["B2"] = d["B2"] - d["B3"]
    # Importaciones finales e impuestos a la demanda final: Cuadro 2 (macro MCS)
    g = _leer(ruta, "Cuadro 2")
    etiquetas = [str(r[2]).strip() if r[2] is not None else "" for r in g]
    enc2 = [str(x).strip() if x is not None else "" for x in g[10]]
    def col(prefijo):
        return [i for i, e in enumerate(enc2) if e.startswith(prefijo)][0]
    c_hog, c_gob, c_isf, c_cap = col("Hogares"), col("Gobierno"), col("Instituciones Sin Fines"), col("Cuenta de capital")
    fila_imp = [i for i, e in enumerate(etiquetas) if e == "P2, P3, P5"][0]
    d["IMfd"] = sum(_num(g[fila_imp][c]) for c in (c_hog, c_gob, c_isf, c_cap))
    d["TAXfd"] = sum(_num(g[etiquetas.index(t)][c]) for t in ("D214", "D211", "D212")
                     for c in (c_hog, c_gob, c_isf, c_cap))
    d["TAXrm"] = 0.0
    d["anio"] = 2021
    return d


# %% [markdown]
# ## 3. Armar la MCS agregada (cuadrada y balanceada)
#
# Cuentas: los sectores, **Trabajo**, **Capital**, **Impuestos**, **Demanda interna**
# (hogares + gobierno + inversión juntos) y **Resto del mundo**.
#
# El ahorro externo (lo que el mundo nos presta para gastar más de lo que producimos)
# sale como residuo: es exactamente lo que hace que las cuentas cuadren.

# %% Construir la matriz
def construir_mcs(d: dict) -> pd.DataFrame:
    S = SECTORES
    total_d1_b2 = d["W"].sum() + d["B2"].sum()
    phi = d["W"].sum() / total_d1_b2               # parte del ingreso mixto que es "salario" (Gollin)
    W = d["W"] + phi * d["B3"]
    K = d["B2"] + (1 - phi) * d["B3"]
    cuentas = S + ["Trabajo", "Capital", "Impuestos", "Demanda interna", "Resto del mundo"]
    mcs = pd.DataFrame(0.0, index=cuentas, columns=cuentas)
    mcs.loc[S, S] = d["Z"].values
    mcs.loc[S, "Demanda interna"] = d["FD"].values
    mcs.loc[S, "Resto del mundo"] = d["E"].values
    mcs.loc["Trabajo", S] = W.values
    mcs.loc["Capital", S] = K.values
    mcs.loc["Impuestos", S] = d["TAX"].values
    mcs.loc["Impuestos", "Demanda interna"] = d["TAXfd"]
    mcs.loc["Impuestos", "Resto del mundo"] = d["TAXrm"]
    mcs.loc["Resto del mundo", S] = d["M"].values
    mcs.loc["Resto del mundo", "Demanda interna"] = d["IMfd"]
    mcs.loc["Demanda interna", "Trabajo"] = W.sum()
    mcs.loc["Demanda interna", "Capital"] = K.sum()
    mcs.loc["Demanda interna", "Impuestos"] = mcs.loc["Impuestos"].sum()
    # Ahorro externo = importaciones - exportaciones - impuestos a las exportaciones
    mcs.loc["Demanda interna", "Resto del mundo"] = (mcs.loc["Resto del mundo"].sum()
                                                     - mcs.loc[S, "Resto del mundo"].sum()
                                                     - d["TAXrm"])
    return mcs


def revisar_balance(mcs: pd.DataFrame, nombre: str):
    filas, cols = mcs.sum(axis=1), mcs.sum(axis=0)
    dif = (filas - cols).abs()
    print(f"\n{nombre}: máxima diferencia fila-columna = {dif.max():,.2f} (miles de millones)")
    if dif.max() > 1.0:
        print(dif.round(1))
    return dif.max()


# %% Correr para 2015 y 2021
d15 = leer_mcs_2015(DATOS / "dane_mcs2015" / "matriz_contabilidad-2015.xlsx")
mcs15 = construir_mcs(d15)
revisar_balance(mcs15, "MCS 2015")
# Producción: la fila de cada sector (ventas) debe igualar su columna (costos)
print("Producción por sector (fila vs. DANE):")
print(pd.DataFrame({"fila MCS": mcs15.loc[SECTORES].sum(axis=1), "DANE": d15["X"]}).round(0))

reparto = d15["B3"] / (d15["B2"] + d15["B3"])  # proporción de ingreso mixto por sector en 2015
d21 = leer_mcs_2021(DATOS / "dane_mcs2021" / "anex-MCS-2021.xlsx", reparto_b3=reparto)
mcs21 = construir_mcs(d21)
revisar_balance(mcs21, "MCS 2021")

# %% Guardar y mostrar en billones de pesos
for anio, m in [(2015, mcs15), (2021, mcs21)]:
    m.to_csv(DATOS / f"mcs_agregada_{anio}.csv", encoding="utf-8-sig")
print("\nMCS 2015 agregada (billones de pesos):")
print((mcs15 / 1000).round(1))
print("\nMCS 2021 agregada (billones de pesos):")
print((mcs21 / 1000).round(1))

# %% [markdown]
# ## 4. Leer la MCS como economista (preguntas para la clase)
#
# 1. ¿Qué fracción de lo que produce MIN se exporta? ¿Y de AGRO y de IND?
# 2. ¿Qué sector paga la mayor parte de su producción en salarios?
# 3. ¿Cuánto nos prestó el resto del mundo (fila "Demanda interna", columna "Resto del mundo")?
# 4. Si el precio del petróleo cae a la mitad, ¿qué filas y columnas cambian primero?

# %% Indicadores rápidos (MCS 2021)
ind = pd.DataFrame({
    "producción": mcs21.loc[SECTORES].sum(axis=1),
    "% exportado": 100 * mcs21.loc[SECTORES, "Resto del mundo"] / mcs21.loc[SECTORES].sum(axis=1),
    "% salarios en el valor agregado": 100 * mcs21.loc["Trabajo", SECTORES]
    / (mcs21.loc["Trabajo", SECTORES] + mcs21.loc["Capital", SECTORES]),
    "% de las exportaciones": 100 * mcs21.loc[SECTORES, "Resto del mundo"] / mcs21.loc[SECTORES, "Resto del mundo"].sum(),
}).round(1)
print(ind)