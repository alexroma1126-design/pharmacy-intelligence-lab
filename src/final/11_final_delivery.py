from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# 1. CONFIGURACION
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
ENS = ROOT / "results/tables/ensembles"
GLOBAL = ROOT / "results/tables/optimization_global"
PRODUCT = ROOT / "results/tables/optimization_product"

OUT = ROOT / "results/tables/final"
FIG = ROOT / "results/figures/final"
DELIVERY = ROOT / "entrega"

for folder in [OUT, FIG, DELIVERY]:
    folder.mkdir(parents=True, exist_ok=True)

KEY = ["sucursal", "producto"]
ID = KEY + ["corte", "h"]

MODEL = "random_forest_directo"
ALPHA = 0.9575

FINAL_CUT = "2025-09"

CUTS = [
    "2025-04",
    "2025-05",
    "2025-06",
    "2025-07"
]

SHOCKS = [
    -0.10,
    -0.05,
    0.0,
    0.05,
    0.10,
    0.15,
    0.20
]


def section(title):
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


section("PHARMACY INTELLIGENCE LAB")

print("FASE 11 - FINAL DECISION AND DELIVERY")
print("Modelo seleccionado:", MODEL)
print("Calibracion historica:", 100*ALPHA)
print("Corte final:", FINAL_CUT)


# =====================================================
# 2. CARGA DE INFORMACION
# =====================================================

pred = pd.read_csv(
    ENS / "07_predicciones_consolidadas.csv"
)

final = pd.read_csv(
    ENS / "07_pronosticos_finales.csv"
)

orders = pd.read_csv(
    RAW / "series_a_pedir.csv"
)

labs = pd.read_csv(
    RAW / "laboratorios_entrega.csv"
)

cost = pd.read_csv(
    RAW / "costos_productos.csv"
)

sales = pd.read_csv(
    RAW / "ventas_mensuales.csv"
)

previous = pd.read_csv(
    GLOBAL / "09_resumen_temporal.csv"
)

candidates = pd.read_csv(
    GLOBAL / "09_pedidos_candidatos.csv"
)

product_factors = pd.read_csv(
    PRODUCT / "10_factores_finales.csv"
)

product_retro = pd.read_csv(
    PRODUCT / "10_optimos_retrospectivos.csv"
)

assert len(pred) == 386904
assert pred.modelo.nunique() == 47

assert len(orders) == 1700
assert len(final) == 1700

assert not orders.duplicated(KEY).any()
assert not final.duplicated(KEY).any()

assert len(cost) == 17
assert len(labs) == 11

assert not cost.duplicated("producto").any()
assert not labs.duplicated("laboratorio").any()

assert sales.periodo.astype(str).max()[:7] == FINAL_CUT

assert (cost.costo_unitario > 0).all()


# =====================================================
# 3. AUDITORIA DEL HORIZONTE
# =====================================================

section("1. HORIZONTES Y SERIES DEL PEDIDO")

labs["h"] = np.ceil(
    labs.dias_entrega / 30
).astype(int)

official = orders.merge(
    labs,
    on="laboratorio",
    validate="many_to_one",
    how="left"
)

assert official.h.notna().all()

official["objetivo"] = [
    str(pd.Period(FINAL_CUT, freq="M") + int(h))
    for h in official.h
]

assert official.groupby("h").size().to_dict() == {
    1: 1418,
    2: 282
}

print(labs.to_string(index=False))

print(
    official.groupby(
        ["h", "objetivo"]
    ).size().to_string()
)

audit = official.merge(
    final[KEY + ["h", "objetivo", MODEL]],
    on=KEY,
    how="outer",
    suffixes=("_oficial", "_modelo"),
    indicator=True,
    validate="one_to_one"
)

assert len(audit) == 1700
assert audit["_merge"].eq("both").all()

assert audit.h_oficial.eq(
    audit.h_modelo
).all()

assert audit.objetivo_oficial.eq(
    audit.objetivo_modelo
).all()

print("PASS - Las 1700 series coinciden")
print("PASS - Horizontes de entrega correctos")
print("PASS - Meses objetivo correctos")


# =====================================================
# 4. RECUPERACION DE PRONOSTICOS HISTORICOS
# =====================================================

data = pred.loc[
    pred.modelo.eq(MODEL)
].copy()

assert len(data) == 8232
assert not data.duplicated(ID).any()

assert np.isfinite(
    data[["F", "D"]].to_numpy()
).all()

assert (data.F > 0).all()
assert (data.D > 0).all()

data = data.merge(
    cost,
    on="producto",
    validate="many_to_one"
)

assert len(data) == 8232

assert data.objetivo.le(FINAL_CUT).all()


def exact_k(frame, alpha):

    D = frame.D.to_numpy(dtype=float)
    F = frame.F.to_numpy(dtype=float)

    required = int(
        np.ceil(alpha * len(frame))
    )

    ratios = D / F

    k = np.partition(
        ratios,
        required - 1
    )[required - 1]

    k = np.nextafter(k, np.inf)

    for _ in range(100):

        if np.sum(k * F >= D) >= required:
            return float(k)

        k = np.nextafter(k, np.inf)

    raise RuntimeError(
        "No se pudo ajustar la precision del factor"
    )


def evaluate(D, Q, C):

    attended = np.minimum(Q, D)

    return {
        "n": len(D),
        "cubiertos": int(np.sum(Q >= D)),
        "servicio_pct": 100*np.mean(Q >= D),
        "demanda": float(D.sum()),
        "unidades_atendidas": float(attended.sum()),
        "fill_rate_pct": (
            100*attended.sum()/D.sum()
        ),
        "unidades_faltantes": (
            np.maximum(D-Q, 0).sum()
        ),
        "capital_parado": (
            np.maximum(Q-D, 0)*C
        ).sum()
    }


# =====================================================
# 5. REPRODUCCION DE LA SELECCION ECONOMICA
# =====================================================

section("2. AUDITORIA DE LA POLITICA SELECCIONADA")

eligible = previous.loc[
    previous.servicio_pct.ge(95)
    & previous.peor_servicio_pct.ge(90)
].sort_values("capital_parado")

assert not eligible.empty

winner = eligible.iloc[0]

assert winner.modelo == MODEL

assert np.isclose(
    winner.nivel_calibracion_pct,
    ALPHA*100
)

print(
    eligible.head(10)[
        [
            "modelo",
            "nivel_calibracion_pct",
            "servicio_pct",
            "peor_servicio_pct",
            "capital_parado"
        ]
    ].round(4).to_string(index=False)
)

print("PASS - Politica economica reproducida")


# =====================================================
# 6. EVALUACION TEMPORAL Y FACTORES
# =====================================================

section("3. REPRODUCCION WALK-FORWARD")

temporal_frames = []
temporal_rows = []

for cut in CUTS:

    hist = data.loc[
        data.corte.lt(cut)
        & data.objetivo.le(cut)
    ].copy()

    test = data.loc[
        data.corte.eq(cut)
    ].copy()

    assert len(hist) > 0

    assert hist.objetivo.le(cut).all()
    assert hist.corte.lt(cut).all()

    k = exact_k(hist, ALPHA)

    test["k"] = k
    test["Q"] = k*test.F

    result = evaluate(
        test.D.to_numpy(),
        test.Q.to_numpy(),
        test.costo_unitario.to_numpy()
    )

    temporal_rows.append({
        "corte": cut,
        "n_calibracion": len(hist),
        "k": k,
        **result
    })

    temporal_frames.append(test)

temporal = pd.concat(
    temporal_frames,
    ignore_index=True
)

temporal_summary = pd.DataFrame(
    temporal_rows
)

assert len(temporal) == 6580

result = evaluate(
    temporal.D.to_numpy(),
    temporal.Q.to_numpy(),
    temporal.costo_unitario.to_numpy()
)

worst = temporal_summary.servicio_pct.min()

assert np.isclose(
    result["servicio_pct"],
    winner.servicio_pct,
    atol=1e-8
)

assert np.isclose(
    worst,
    winner.peor_servicio_pct,
    atol=1e-8
)

assert np.isclose(
    result["capital_parado"],
    winner.capital_parado,
    rtol=0,
    atol=0.01
)

print(
    temporal_summary.round(4).to_string(
        index=False
    )
)

print("\nRESULTADOS ACUMULADOS")

for name, value in result.items():
    print(f"{name}: {value:,.4f}")

print(f"Peor corte: {worst:.4f}%")
print("PASS - Resultados temporales reproducidos")


# =====================================================
# 7. PRUEBA DE ESTRES
# =====================================================

section("4. SENSIBILIDAD ANTE CAMBIOS DE DEMANDA")

stress_rows = []

for shock in SHOCKS:

    D = temporal.D.to_numpy() * (1+shock)

    Q = temporal.Q.to_numpy()

    C = temporal.costo_unitario.to_numpy()

    metrics = evaluate(D, Q, C)

    worst_stress = []

    for cut, group in temporal.groupby("corte"):

        service = 100*np.mean(
            group.Q >= group.D*(1+shock)
        )

        worst_stress.append(service)

    stress_rows.append({
        "shock_demanda_pct": 100*shock,
        "peor_corte_pct": min(worst_stress),
        **metrics
    })

stress = pd.DataFrame(stress_rows)

print(
    stress[
        [
            "shock_demanda_pct",
            "servicio_pct",
            "peor_corte_pct",
            "fill_rate_pct",
            "capital_parado"
        ]
    ].round(4).to_string(index=False)
)

print("\nEstos escenarios son hipoteticos.")
print("No corresponden a las ventas reales de prueba.")


# =====================================================
# 8. FACTOR DEFINITIVO
# =====================================================

section("5. FACTOR FINAL DE REPOSICION")

hist = data.loc[
    data.corte.lt(FINAL_CUT)
    & data.objetivo.le(FINAL_CUT)
].copy()

assert len(hist) == 8232

k_final = exact_k(
    hist,
    ALPHA
)

print(f"Factor final: {k_final:.12f}")

assert 0.8 <= k_final <= 3.0

print("PASS - Factor final dentro del rango")


# =====================================================
# 9. GENERACION DEL PEDIDO
# =====================================================

section("6. GENERACION DE LOS 1700 PEDIDOS")

detail = official.merge(
    final[KEY + [MODEL]],
    on=KEY,
    validate="one_to_one",
    how="left"
)

detail = detail.merge(
    cost,
    on="producto",
    validate="many_to_one"
)

categories = sales[
    ["producto", "categoria"]
].drop_duplicates()

assert not categories.duplicated(
    "producto"
).any()

detail = detail.merge(
    categories,
    on="producto",
    validate="many_to_one"
)

detail["modelo"] = MODEL
detail["k"] = k_final
detail["F"] = detail[MODEL]

detail["unidades_a_pedir"] = (
    detail.F * k_final
)

detail["inversion_USD"] = (
    detail.unidades_a_pedir
    * detail.costo_unitario
)

assert len(detail) == 1700

assert not detail.duplicated(KEY).any()

assert np.isfinite(
    detail.unidades_a_pedir
).all()

assert detail.unidades_a_pedir.ge(0).all()


# =====================================================
# 10. REPRODUCCION DEL PEDIDO CANDIDATO
# =====================================================

section("7. CONTROL CONTRA LA FASE 9")

reference = candidates.loc[
    candidates.restriccion.eq(
        "servicio_global_95"
    )
].copy()

assert len(reference) == 1700
assert reference.modelo.eq(MODEL).all()

check = detail.merge(
    reference[KEY + ["Q_candidato"]],
    on=KEY,
    validate="one_to_one"
)

assert len(check) == 1700

assert np.allclose(
    check.unidades_a_pedir,
    check.Q_candidato,
    rtol=0,
    atol=1e-8
)

budget = detail.inversion_USD.sum()

assert np.isclose(
    budget,
    574578.633052022,
    rtol=0,
    atol=0.01
)

print("PASS - Cantidades candidatas reproducidas")

print(
    f"Inversion final: ${budget:,.2f}"
)

print(
    "Unidades totales:",
    f"{detail.unidades_a_pedir.sum():,.4f}"
)


# =====================================================
# 11. RESUMENES DEL PEDIDO
# =====================================================

section("8. DISTRIBUCION DEL PEDIDO FINAL")


def order_summary(grouping):

    return detail.groupby(grouping).agg(
        series=("producto", "size"),
        demanda_pronosticada=("F", "sum"),
        unidades_pedidas=(
            "unidades_a_pedir", "sum"
        ),
        inversion_USD=("inversion_USD", "sum")
    ).reset_index()


by_h = order_summary(
    ["h", "objetivo"]
)

by_product = order_summary(
    ["producto", "categoria"]
)

by_lab = order_summary(
    ["laboratorio", "dias_entrega", "h"]
)

by_branch = order_summary(
    ["sucursal"]
)

by_category = order_summary(
    ["categoria"]
)

print("\nPOR HORIZONTE")
print(by_h.round(4).to_string(index=False))

print("\nPOR PRODUCTO")
print(
    by_product.sort_values(
        "inversion_USD",
        ascending=False
    ).round(4).to_string(index=False)
)

print("\nPOR LABORATORIO")
print(by_lab.round(4).to_string(index=False))


# =====================================================
# 12. AUDITORIA DE LA PARTE 4
# =====================================================

section("9. POLITICA DIFERENCIADA DEL EXAMEN")

part4 = product_factors.loc[
    product_factors.modelo.eq(
        "ganadores_por_horizonte"
    )
    & product_factors.metodo.eq(
        "diferenciado_MILP"
    )
    & product_factors.escenario.eq(
        "categoria_90"
    )
    & product_factors.nivel_calibracion_pct.eq(90)
].copy()

assert len(part4) == 17
assert part4.k.nunique() >= 3

part4 = part4.merge(
    cost,
    on="producto",
    validate="one_to_one"
)

part4_metrics = product_retro.loc[
    product_retro.modelo.eq(
        "ganadores_por_horizonte"
    )
    & product_retro.metodo.eq(
        "diferenciado_MILP"
    )
    & product_retro.escenario.eq(
        "categoria_90"
    )
    & product_retro.nivel_calibracion_pct.eq(90)
].copy()

assert len(part4_metrics) == 1

print(
    part4[
        [
            "producto",
            "categoria",
            "costo_unitario",
            "k"
        ]
    ].round(4).to_string(index=False)
)

print(
    part4_metrics[
        [
            "servicio_pct",
            "servicio_global_comparable",
            "capital_parado",
            "capital_global_comparable",
            "ahorro_misma_cobertura"
        ]
    ].round(4).to_string(index=False)
)

print("PASS - Politica diferenciada disponible")
print("No se utiliza para el pedido definitivo.")


# =====================================================
# 13. ARCHIVO OFICIAL
# =====================================================

section("10. EXPORTACION DEL ARCHIVO OFICIAL")

COLUMNS = [
    "sucursal",
    "producto",
    "unidades_a_pedir"
]

submission = detail[COLUMNS].copy()

# Recuperar el orden original del archivo del profesor.

submission = orders[KEY].merge(
    submission,
    on=KEY,
    validate="one_to_one",
    how="left"
)

assert submission.columns.tolist() == COLUMNS

assert len(submission) == 1700

assert not submission.duplicated(KEY).any()

assert not submission.isna().any().any()

assert np.isfinite(
    submission.unidades_a_pedir
).all()

assert submission.unidades_a_pedir.ge(0).all()

destination = DELIVERY / "pedidos.csv"

# Conservar la precision numerica de los pedidos.
# El examen no exige cantidades enteras.

submission.to_csv(
    destination,
    index=False,
    encoding="utf-8"
)

# Verificar el archivo ya escrito en disco.

loaded = pd.read_csv(destination)

assert loaded.columns.tolist() == COLUMNS
assert len(loaded) == 1700

assert not loaded.isna().any().any()
assert not loaded.duplicated(KEY).any()

assert loaded[KEY].equals(orders[KEY])

assert np.allclose(
    loaded.unidades_a_pedir,
    submission.unidades_a_pedir,
    rtol=0,
    atol=1e-10
)

checksum = hashlib.sha256(
    destination.read_bytes()
).hexdigest()

print("PASS - Exactamente tres columnas")
print("PASS - Exactamente 1700 filas")
print("PASS - Sin duplicados")
print("PASS - Sin valores vacios")
print("PASS - Sin cantidades negativas")
print("PASS - Orden original conservado")
print("PASS - Archivo verificado despues de escribir")

print("\nPRIMEROS 10 PEDIDOS")

print(
    loaded.head(10).to_string(
        index=False
    )
)

print("\nSHA-256:", checksum)


# =====================================================
# 14. EXPORTACION CIENTIFICA
# =====================================================

tables = {
    "11_evaluacion_temporal": temporal_summary,
    "11_detalle_temporal": temporal,
    "11_prueba_estres": stress,
    "11_pedido_detallado": detail,
    "11_pedido_por_horizonte": by_h,
    "11_pedido_por_producto": by_product,
    "11_pedido_por_laboratorio": by_lab,
    "11_pedido_por_sucursal": by_branch,
    "11_pedido_por_categoria": by_category,
    "11_parte4_factores": part4,
    "11_parte4_comparacion": part4_metrics,
    "11_politicas_robustas": eligible
}

for name, frame in tables.items():

    frame.to_csv(
        OUT / f"{name}.csv",
        index=False
    )

manifest = {
    "proyecto": "Pharmacy Intelligence Lab",
    "fase": 11,
    "modelo": MODEL,
    "corte": FINAL_CUT,
    "nivel_calibracion_pct": ALPHA*100,
    "factor_final": k_final,
    "series": len(submission),
    "unidades_pedidas": float(
        detail.unidades_a_pedir.sum()
    ),
    "inversion_USD": float(budget),
    "servicio_temporal_pct": float(
        result["servicio_pct"]
    ),
    "peor_corte_pct": float(worst),
    "fill_rate_temporal_pct": float(
        result["fill_rate_pct"]
    ),
    "capital_parado_temporal_USD": float(
        result["capital_parado"]
    ),
    "servicio_final_real": None,
    "capital_parado_final_real": None,
    "archivo": "pedidos.csv",
    "sha256": checksum
}

with open(
    OUT / "11_manifest.json",
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        manifest,
        file,
        ensure_ascii=False,
        indent=4
    )


# =====================================================
# 15. FIGURAS FINALES
# =====================================================

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2
})

BLUE = "#173B63"
GREEN = "#208568"
GOLD = "#D5A34F"


def savefig(name):

    plt.tight_layout()

    plt.savefig(
        FIG / name,
        bbox_inches="tight"
    )

    plt.close()


# 15.1. Sensibilidad ante cambios de demanda.

plt.figure(figsize=(10, 6))

plt.plot(
    stress.shock_demanda_pct,
    stress.servicio_pct,
    color=BLUE,
    marker="o",
    label="Servicio acumulado"
)

plt.plot(
    stress.shock_demanda_pct,
    stress.peor_corte_pct,
    color=GREEN,
    marker="s",
    label="Peor corte"
)

plt.axhline(
    90,
    color=GOLD,
    linestyle="--",
    label="Objetivo 90%"
)

plt.xlabel("Cambio hipotetico de demanda (%)")
plt.ylabel("Nivel de servicio (%)")
plt.title("Prueba de estres de la politica final")
plt.legend()

savefig("11_prueba_estres.png")


# 15.2. Inversion por producto.

z = by_product.sort_values(
    "inversion_USD"
)

plt.figure(figsize=(10, 7))

plt.barh(
    z.producto,
    z.inversion_USD,
    color=BLUE
)

plt.xlabel("Inversion de compra (USD)")
plt.title("Distribucion final por producto")
plt.ticklabel_format(style="plain", axis="x")

savefig("11_inversion_producto.png")


# 15.3. Distribucion por horizonte.

plt.figure(figsize=(8, 5))

plt.bar(
    by_h.objetivo,
    by_h.inversion_USD,
    color=[BLUE, GOLD]
)

plt.xlabel("Mes cubierto")
plt.ylabel("Inversion estimada (USD)")
plt.title("Presupuesto por horizonte")
plt.ticklabel_format(style="plain", axis="y")

savefig("11_inversion_horizonte.png")


# 15.4. Servicio temporal de la politica final.

plt.figure(figsize=(9, 5))

plt.plot(
    temporal_summary.corte,
    temporal_summary.servicio_pct,
    color=BLUE,
    marker="o"
)

plt.axhline(
    90,
    color=GOLD,
    linestyle="--"
)

plt.xlabel("Corte de decision")
plt.ylabel("Servicio observado (%)")
plt.title("Robustez temporal de la politica final")

savefig("11_servicio_temporal.png")


# =====================================================
# 16. RESUMEN FINAL
# =====================================================

section("FASE 11 COMPLETADA")

print("Modelo:", MODEL)
print("Factor final:", f"{k_final:.12f}")
print("Series:", len(submission))

print(
    "Servicio temporal:",
    f"{result['servicio_pct']:.4f}%"
)

print(
    "Peor corte:",
    f"{worst:.4f}%"
)

print(
    "Inversion final:",
    f"${budget:,.2f}"
)

print("Tablas generadas:", len(tables))
print("Figuras generadas: 4")

print("\nCONTROL METODOLOGICO")
print("1. Politica final seleccionada por robustez.")
print("2. No se utilizaron etiquetas futuras.")
print("3. Horizontes verificados con los laboratorios.")
print("4. Pedido final reproducible.")
print("5. Cantidades fraccionarias conservadas.")
print("6. Estres evaluado sobre datos historicos.")
print("7. No se garantiza el servicio futuro.")
print("8. Capital parado final desconocido.")

print("\nARCHIVO OFICIAL:")
print(destination)

print("\nTablas:", OUT)
print("Figuras:", FIG)
