# %% [markdown]
# # Semana 13 · Paso 2: un modelo de equilibrio general computable (EGC) para Colombia
#
# Microeconomía II · UNAL · 2026-II · Prof. Hernando Hernández Lasso
#
# **La receta de un EGC (Shoven y Whalley; Monsalve, sec. 9.5):**
# 1. Hacer una pregunta (¿qué pasa si el precio del petróleo cae 45%?).
# 2. Escoger una teoría ya probada (el equilibrio general walrasiano del curso).
# 3. Elegir formas funcionales (Cobb-Douglas y Leontief: las más sencillas).
# 4. **Calibrar**: escoger los parámetros para que el modelo reproduzca EXACTAMENTE la MCS.
# 5. Correr el experimento: cambiar un parámetro y volver a buscar el equilibrio.
#
# **El modelo en palabras (una economía pequeña y abierta):**
# - Cuatro sectores. AGRO, MIN e IND venden a precios internacionales (en dólares) por la tasa
#   de cambio `e`. SERV no se comercia: su precio `P_SERV` lo fija la oferta y la demanda internas.
# - Cada sector produce con insumos en proporciones fijas (Leontief, la matriz del DANE) y con
#   valor agregado Cobb-Douglas de trabajo y capital.
# - El trabajo se mueve entre sectores; el capital está "pegado" a su sector (corto plazo, 2-3 años).
#   Para pensar el largo plazo, cambie a mano `Kbar` (p. ej., menos capital en MIN, más en IND).
# - Un solo agente, la "demanda interna" (hogares + gobierno + inversión), recibe salarios,
#   ganancias, impuestos y el ahorro externo, y lo gasta en proporciones fijas (Cobb-Douglas).
#   Ojo: por el teorema SMD (semana 10) sabemos que este "agente representativo" es un supuesto heroico.
# - El ahorro externo (en dólares) está fijo: si caen las exportaciones de petróleo, la tasa
#   de cambio real debe subir hasta que otras exportaciones o menores importaciones cierren la brecha.
# - Numerario: el índice de precios al consumidor (IPC) vale 1. Así, `e` es la tasa de cambio REAL
#   y `w` es el salario REAL.
#
# **Incógnitas:** `e`, `w` y `P_SERV`. **Ecuaciones:** mercado de trabajo, mercado de SERV y IPC = 1.
# El mercado de divisas se cumple solo: es la ley de Walras.

# %% Librerías y datos
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 12)
from scipy.optimize import root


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
    raise FileNotFoundError("No encuentro la carpeta 'datos'. Abra la carpeta 'Laboratorio' en Positron.")


DATOS = carpeta_datos()
ANIO_MCS = 2021          # MCS 2021 para El Niño 2023-2024
mcs = pd.read_csv(DATOS / f"mcs_agregada_{ANIO_MCS}.csv", index_col=0, encoding="utf-8-sig")
S = ["AGRO", "MIN", "IND", "ELEC", "SERV"]
TRANSABLE = {"AGRO": True, "MIN": True, "IND": True, "ELEC": False, "SERV": False}
NT = [s for s in S if not TRANSABLE[s]]     # sectores no transables
print((mcs / 1000).round(1))

# %% [markdown]
# ## 1. Calibración: los parámetros salen de la MCS
#
# Truco de la calibración: medimos las cantidades en "unidades de un peso del año base", así que
# todos los precios del año base valen 1. Con Cobb-Douglas, cada parámetro es una participación
# que se lee directamente en la matriz.

# %% Calibración
def calibrar(mcs: pd.DataFrame) -> dict:
    X = mcs.loc[S].sum(axis=1)                       # producción = suma de la fila
    Z = mcs.loc[S, S]
    W = mcs.loc["Trabajo", S]
    K = mcs.loc["Capital", S]
    VA = W + K
    p = {
        "a": Z.div(X, axis=1),                       # a[r, s]: insumo r por peso de producción de s
        "m": mcs.loc["Resto del mundo", S] / X,      # insumo importado por peso de producción
        "v": VA / X,                                 # valor agregado por peso de producción
        "tp": mcs.loc["Impuestos", S] / X,           # impuestos netos a la producción
        "alfa": W / VA,                              # participación del trabajo en el valor agregado
        "Kbar": K.copy(),                            # dotación de capital de cada sector
        "Lbar": W.sum(),                             # dotación total de trabajo
    }
    p["A"] = VA / (W ** p["alfa"] * K ** (1 - p["alfa"]))   # productividad total de los factores
    gasto_dom = mcs.loc[S, "Demanda interna"]
    gasto_imp = mcs.loc["Resto del mundo", "Demanda interna"]
    tc = mcs.loc["Impuestos", "Demanda interna"] / (gasto_dom.sum() + gasto_imp)
    total = mcs.loc[:, "Demanda interna"].sum()
    p["beta"] = pd.concat([gasto_dom, pd.Series({"IMP": gasto_imp})]) * (1 + tc) / total
    p["tc"] = pd.Series(tc, index=p["beta"].index)                     # IVA y otros impuestos al consumo
    # Ahorro externo (en dólares del año base). Sumamos los impuestos a las exportaciones, que el
    # modelo no separa, para que el ingreso de la demanda interna cuadre con la MCS.
    p["F"] = mcs.loc["Demanda interna", "Resto del mundo"] + mcs.loc["Impuestos", "Resto del mundo"]
    p["E_nt"] = mcs.loc[NT, "Resto del mundo"]                          # exportaciones de no transables (fijas)
    p["pw"] = pd.Series(1.0, index=S + ["IMP"])                         # precios internacionales (año base = 1)
    p["X0"], p["VA0"] = X, VA
    return p


base = calibrar(mcs)
print("Participación del trabajo en el valor agregado:\n", base["alfa"].round(3))
print("Participaciones del gasto interno (beta):\n", base["beta"].round(3))


# %% [markdown]
# ## 2. El equilibrio: dado (e, w, P_SERV), calculamos todo lo demás
#
# 1. Precios: transables = e × precio mundial; SERV = P_SERV; importados = e.
# 2. Precio del valor agregado (lo que le queda al sector tras pagar insumos e impuestos):
#    `PVA_s = [P_s (1 - tp_s) - Σ_r a_rs P_r - m_s e] / v_s`
# 3. Cada sector contrata trabajo hasta que el valor del producto marginal iguala el salario:
#    `L_s = K_s (α_s A_s PVA_s / w)^(1/(1-α_s))`
# 4. Producción, ingresos y demandas. Revisamos si los mercados se vacían.

# %% Funciones del modelo
def resolver_sector(p, PVA, w):
    """Empleo, valor agregado y pagos al capital de cada sector (capital fijo en su sector)."""
    a, A, K = p["alfa"], p["A"], p["Kbar"]
    PVA = PVA.clip(lower=1e-9)
    L = K * (a * A * PVA / w) ** (1 / (1 - a))       # demanda de trabajo: w = PVA * PMgL
    VA = A * L ** a * K ** (1 - a)
    rK = (1 - a) * PVA * VA                           # lo que queda para el capital
    return L, VA, rK


def equilibrio(p: dict, x: np.ndarray, salario_fijo: float | None = None, detalle: bool = False):
    """x = [log e, log w, log P_SERV]. Devuelve los residuos (o el detalle de la economía)."""
    e, w = np.exp(x[0]), np.exp(x[1])
    if salario_fijo is not None:
        w = salario_fijo
    P = pd.Series({s: e * p["pw"][s] for s in S if TRANSABLE[s]})
    for j, s in enumerate(NT):
        P[s] = np.exp(x[2 + j])
    P = P[S]
    P_imp = e * p["pw"]["IMP"]
    costo_insumos = p["a"].mul(P, axis=0).sum(axis=0) + p["m"] * P_imp
    PVA = (P * (1 - p["tp"]) - costo_insumos) / p["v"]
    L, VA, rK = resolver_sector(p, PVA, w)
    X = VA / p["v"]
    # Ingreso de la demanda interna
    Y0 = w * L.sum() + rK.sum() + (p["tp"] * P * X).sum() + e * p["F"]
    Pc = pd.concat([P, pd.Series({"IMP": P_imp})])
    tc = p["tc"]
    Y = Y0 / (1 - (p["beta"] * tc / (1 + tc)).sum())
    C = p["beta"] * Y / (Pc * (1 + tc))
    demanda_intermedia = p["a"].mul(X, axis=1).sum(axis=1)
    exportaciones = X - demanda_intermedia - C[S]
    ipc = np.exp((p["beta"] * np.log(Pc * (1 + tc) / (1 + base["tc"]))).sum())
    residuos = [np.log(ipc)]
    for s in NT:
        residuos.append((X[s] - demanda_intermedia[s] - C[s] - p["E_nt"][s]) / p["X0"][s])
    if salario_fijo is None:
        residuos.append((L.sum() - p["Lbar"]) / p["Lbar"])
    if not detalle:
        return np.array(residuos)
    return {"e": e, "w": w, "P": P, "PVA": PVA, "L": L, "VA": VA, "X": X, "rK": rK, "Y": Y,
            "C": C, "export": exportaciones, "ipc": ipc, "residuos": residuos,
            "desempleo": 1 - L.sum() / p["Lbar"],
            "importaciones": (p["m"] * X).sum() + C["IMP"]}


def resolver(p: dict, salario_fijo: float | None = None) -> dict:
    """Busca (e, w, P_SERV) que vacían los mercados. Empieza en el equilibrio inicial (todo = 1)."""
    if salario_fijo is None:
        f = lambda x: equilibrio(p, x)
        armar = lambda z: z
        z0 = np.zeros(2 + len(NT))
    else:
        armar = lambda z: np.concatenate([[z[0], np.log(salario_fijo)], z[1:]])
        f = lambda z: equilibrio(p, armar(z), salario_fijo=salario_fijo)
        z0 = np.zeros(1 + len(NT))
    z = z0
    if np.max(np.abs(f(z0))) > 1e-10:                 # si no estamos ya en el equilibrio, buscarlo
        for metodo in ("hybr", "lm"):
            sol = root(f, z0, method=metodo, tol=1e-12)
            if np.max(np.abs(f(sol.x))) < 1e-8:
                z = sol.x
                break
        else:
            raise RuntimeError("No encontré el equilibrio: pruebe un choque más pequeño.")
    return equilibrio(p, armar(z), salario_fijo=salario_fijo, detalle=True)


# %% [markdown]
# ## 3. Prueba de réplica: el modelo sin choques debe reproducir la MCS
#
# Si la calibración está bien, el equilibrio inicial tiene todos los precios en 1 y las
# cantidades iguales a las de la matriz. Es la "prueba de humo" de todo modelo EGC.

# %% Réplica
eq0 = resolver(base)
print(f"e = {eq0['e']:.6f}, w = {eq0['w']:.6f}, P_SERV = {eq0['P']['SERV']:.6f}")
print("Producción modelo vs. MCS:")
print(pd.DataFrame({"modelo": eq0["X"], "MCS": base["X0"]}).round(1))
assert np.allclose(eq0["X"], base["X0"], rtol=1e-6), "La réplica falló: revise la calibración"

# %% [markdown]
# ## 4. El experimento: cae el precio internacional de la minería
#
# Entre 2014 y 2016 el Brent pasó de más de 100 dólares a menos de 50 en promedio anual.
# El sector MIN incluye carbón y otros minerales, que cayeron menos, así que usamos -45%.
# Aproximación honesta: usamos la estructura de 2015 como foto de la economía antes del choque.

# %% Escenarios (edite aquí para su proyecto)
def escenario(**cambios) -> dict:
    """Copia los parámetros base y aplica cambios. Ejemplo: escenario(pw={'MIN': 0.55})."""
    p = {k: (v.copy() if hasattr(v, "copy") else v) for k, v in base.items()}
    for clave, valor in cambios.items():
        if isinstance(valor, dict):
            for k2, v2 in valor.items():
                p[clave][k2] = v2
        else:
            p[clave] = valor
    return p


def comparar(eq1: dict, eq0: dict = eq0) -> pd.DataFrame:
    """Cambios porcentuales frente al equilibrio inicial."""
    pct = lambda a, b: 100 * (a / b - 1)
    filas = {}
    for s in S:
        filas[s] = {
            "producción real": pct(eq1["VA"][s], eq0["VA"][s]),
            "empleo": pct(eq1["L"][s], eq0["L"][s]),
            "renta del capital": pct(eq1["rK"][s] / eq1["ipc"], eq0["rK"][s]),
            "exportaciones netas (valor real)": pct(eq1["export"][s] * eq1["P"][s], eq0["export"][s] * eq0["P"][s])
            if abs(eq0["export"][s]) > 1 else np.nan,
        }
    return pd.DataFrame(filas).T.round(1)


def resumen(eq1: dict, eq0: dict = eq0) -> pd.Series:
    pct = lambda a, b: 100 * (a / b - 1)
    pib0 = eq0["VA"].sum()
    return pd.Series({
        "tasa de cambio real (e)": pct(eq1["e"], eq0["e"]),
        "precio relativo SERV/transables": pct(eq1["P"]["SERV"] / eq1["e"], eq0["P"]["SERV"] / eq0["e"]),
        "salario real": pct(eq1["w"], eq0["w"]),
        "PIB real (valor agregado a precios base)": pct(eq1["VA"].sum(), pib0),
        "gasto interno real (bienestar)": pct(eq1["Y"] / eq1["ipc"], eq0["Y"] / eq0["ipc"]),
        "importaciones (volumen)": pct(eq1["importaciones"], eq0["importaciones"]),
        "desempleo (puntos)": 100 * eq1["desempleo"],
    }).round(1)


# %% Experimento El Niño 2023-2024: comparar AGRO transable vs. no transable
CHOQUE_AGRO = -0.05   # -5% en productividad A de AGRO (preliminar; ajustar con fuente)
CHOQUE_ELEC = -0.05   # -5% en productividad A de ELEC (ver sensibilidad con -0.10)

for nombre, agro_tr in [("agro_transable", True), ("agro_no_transable", False)]:
    TRANSABLE["AGRO"] = agro_tr
    NT = [s for s in S if not TRANSABLE[s]]
    base = calibrar(mcs)
    eq0 = resolver(base)
    p_nino = escenario(A={
        "AGRO": base["A"]["AGRO"] * (1 + CHOQUE_AGRO),
        "ELEC": base["A"]["ELEC"] * (1 + CHOQUE_ELEC),
    })
    eq1 = resolver(p_nino)
    r = resumen(eq1, eq0)
    c = comparar(eq1, eq0)
    c["precio rel %"] = (100 * (eq1["P"] / eq0["P"] - 1)).round(1)
    c["VA rel (pp)"] = (c["producción real"] - r["PIB real (valor agregado a precios base)"]).round(1)
    c.to_csv(DATOS / f"resultado_nino_{nombre}.csv", encoding="utf-8-sig")
    r.to_csv(DATOS / f"resumen_nino_{nombre}.csv", encoding="utf-8-sig")
    print(f"\n=== EL NIÑO ({nombre.upper()}) ===")
    print(r)
    print(c)

# %% Sensibilidad al tamaño del choque (con AGRO no transable)
TRANSABLE["AGRO"] = False
NT = [s for s in S if not TRANSABLE[s]]
base = calibrar(mcs)
eq0 = resolver(base)

filas = {}
for c_agro, c_elec in [(-0.03, -0.05), (-0.05, -0.05), (-0.05, -0.10), (-0.08, -0.10)]:
    eq = resolver(escenario(A={"AGRO": base["A"]["AGRO"] * (1 + c_agro),
                               "ELEC": base["A"]["ELEC"] * (1 + c_elec)}))
    r = resumen(eq, eq0)
    c = comparar(eq, eq0)["producción real"]
    p_rel = 100 * (eq["P"] / eq0["P"] - 1)
    etq = f"AGRO {int(c_agro*100)}%, ELEC {int(c_elec*100)}%"
    filas[etq] = {
        "PIB %": r["PIB real (valor agregado a precios base)"],
        "AGRO %": c["AGRO"], "IND %": c["IND"], "ELEC %": c["ELEC"],
        "P_AGRO %": round(p_rel["AGRO"], 1), "P_ELEC %": round(p_rel["ELEC"], 1),
    }
sens = pd.DataFrame(filas).T
print("\n=== SENSIBILIDAD (AGRO NO TRANSABLE) ===")
print(sens)
sens.to_csv(DATOS / "sensibilidad_nino.csv", encoding="utf-8-sig")