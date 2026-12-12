from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# 1. CONFIGURACION
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

ENS = ROOT / "results/tables/ensembles"
RAW = ROOT / "data/raw"

OUT = ROOT / "results/tables/uncertainty"
FIG = ROOT / "results/figures/uncertainty"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 42
N_BOOT = 5000
MIN_CAL = 200

KEY = ["sucursal", "producto"]
ID = KEY + ["corte", "h"]

CUTS = [
    "2025-03",
    "2025-04",
    "2025-05",
    "2025-06",
    "2025-07"
]

FINAL_CUT = "2025-09"

MODELS = [
    "media_exponencial",
    "random_forest_directo",
    "extra_trees_directo",
    "lightgbm_multiplicativo",
    "catboost_multiplicativo",
    "ens_neuronal",
    "ens_clasico",
    "ens_bagging",
    "ens_lp_global",
    "ens_lp_horizonte",
    "ens_lp_regularizado"
]

COMPARISONS = [
    ("media_exponencial", "ens_neuronal"),
    ("media_exponencial", "random_forest_directo"),
    ("lightgbm_multiplicativo", "ens_neuronal"),
    ("catboost_multiplicativo", "ens_neuronal"),
    ("ens_clasico", "ens_neuronal"),
    ("random_forest_directo", "ens_neuronal"),
    ("catboost_multiplicativo", "ens_lp_horizonte"),
    ("random_forest_directo", "ens_bagging")
]

LEVELS = [0.80, 0.90, 0.95]

RISK_LEVELS = [
    0.90,
    0.925,
    0.95,
    0.975,
    0.99
]

SCOPES = ["global", "horizonte"]

def section(title):

    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


section("PHARMACY INTELLIGENCE LAB")

print("FASE 8 - STATISTICAL UNCERTAINTY AND RISK")
print("Semilla:", SEED)
print("Remuestreos:", N_BOOT)


# =====================================================
# 2. CARGA Y AUDITORIA
# =====================================================

pred = pd.read_csv(
    ENS / "07_predicciones_consolidadas.csv"
)

final = pd.read_csv(
    ENS / "07_pronosticos_finales.csv"
)

cost = pd.read_csv(
    RAW / "costos_productos.csv"
)

assert pred.modelo.nunique() == 47
assert len(pred) == 386904
assert len(final) == 1700

assert not pred.duplicated(
    ID + ["modelo"]
).any()

truth = pred[
    ID + ["objetivo", "D"]
].drop_duplicates()

assert len(truth) == 8232
assert not truth.duplicated(ID).any()

matrix = pred.pivot(
    index=ID,
    columns="modelo",
    values="F"
).reset_index()

data = truth.merge(
    matrix,
    on=ID,
    validate="one_to_one"
)

data = data.merge(
    cost,
    on="producto",
    validate="many_to_one"
)

assert len(data) == 8232

assert (data.D > 0).all()
assert (data.costo_unitario > 0).all()

assert np.isfinite(
    data[MODELS].to_numpy()
).all()

assert np.isfinite(
    final[MODELS].to_numpy()
).all()

assert (data[MODELS] > 0).all().all()
assert (final[MODELS] > 0).all().all()

assert not final.duplicated(KEY).any()

print("PASS - Integridad de datos")
print("Casos oficiales:", len(data))
print("Modelos seleccionados:", len(MODELS))
print("Series finales:", len(final))
print("Meses objetivo:", sorted(data.objetivo.unique()))


# =====================================================
# 3. BOOTSTRAP PAREADO POR BLOQUES
# =====================================================

def paired_bootstrap(frame, a, b, groups):

    z = frame.copy()

    z["error_a"] = (
        z[a] - z.D
    ).abs()

    z["error_b"] = (
        z[b] - z.D
    ).abs()

    z["diferencia"] = (
        z.error_a - z.error_b
    )

    aggregate = z.groupby(
        groups
    ).agg(
        diferencia=("diferencia", "sum"),
        demanda=("D", "sum")
    )

    delta = aggregate.diferencia.to_numpy()
    demand = aggregate.demanda.to_numpy()

    n = len(aggregate)

    assert n >= 2
    assert (demand > 0).all()

    rng = np.random.default_rng(SEED)

    probabilities = np.full(n, 1/n)

    samples = []

    # Procesamiento por lotes para ahorrar memoria.

    for start in range(0, N_BOOT, 250):

        size = min(
            250,
            N_BOOT-start
        )

        weights = rng.multinomial(
            n,
            probabilities,
            size=size
        )

        numerator = weights @ delta
        denominator = weights @ demand

        values = 100 * numerator / denominator

        samples.append(values)

    samples = np.concatenate(samples)

    observed = (
        100 * delta.sum() / demand.sum()
    )

    lo, hi = np.quantile(
        samples,
        [0.025, 0.975]
    )

    return {
        "n": len(z),
        "n_bloques": n,
        "delta_observado_pp": observed,
        "delta_mediano_pp": np.median(samples),
        "IC95_inferior_pp": lo,
        "IC95_superior_pp": hi,
        "remuestreos_favorables_pct": (
            100*np.mean(samples > 0)
        ),
        "IC_excluye_cero": bool(
            lo > 0 or hi < 0
        )
    }


section("1. BOOTSTRAP ESTADISTICO PAREADO")

boot_rows = []

for horizon in ["global", "H1", "H2"]:

    if horizon == "global":
        z = data.copy()
    else:
        z = data.loc[
            data.h.eq(int(horizon[-1]))
        ].copy()

    for a, b in COMPARISONS:

        for scheme, groups in [
            ("mes_objetivo", ["objetivo"]),
            ("serie_completa", KEY)
        ]:

            result = paired_bootstrap(
                z,
                a,
                b,
                groups
            )

            boot_rows.append({
                "horizonte": horizon,
                "modelo_A": a,
                "modelo_B": b,
                "esquema": scheme,
                **result
            })

bootstrap = pd.DataFrame(boot_rows)

print(
    bootstrap.loc[
        bootstrap.esquema.eq("mes_objetivo")
    ].round(4).to_string(index=False)
)


# =====================================================
# 4. CALIBRACION CAUSAL
# =====================================================

def calibration_at(cut, h=None):

    hist = data.loc[
        data.corte.lt(cut)
        & data.objetivo.le(cut)
    ].copy()

    assert hist.corte.lt(cut).all()
    assert hist.objetivo.le(cut).all()

    if h is None:
        return hist, "global"

    local = hist.loc[
        hist.h.eq(h)
    ]

    if len(local) >= MIN_CAL:
        return local, "horizonte"

    # Cuando no hay suficiente historial H2,
    # se utiliza la calibracion global disponible.

    return hist, "global_respaldo"


def ratios(frame, model):

    r = (
        frame.D.to_numpy()
        / frame[model].to_numpy()
    )

    assert np.isfinite(r).all()
    assert (r > 0).all()

    return r


def minimum_k(r, alpha):

    ordered = np.sort(r)

    index = int(
        np.ceil(alpha*len(ordered))
    ) - 1

    k = ordered[index]

    return np.nextafter(k, np.inf)


# =====================================================
# 5. INTERVALOS PREDICTIVOS
# =====================================================

def interval_quantiles(r, nominal):

    tail = (1-nominal)/2

    lo = np.quantile(
        r,
        tail,
        method="lower"
    )

    hi = np.quantile(
        r,
        1-tail,
        method="higher"
    )

    return float(lo), float(hi)


section("2. INTERVALOS PREDICTIVOS TEMPORALES")

interval_frames = []

for model in MODELS:

    for scope in SCOPES:

        # Marzo se excluye porque no existe
        # historial previo de errores oficiales.

        for cut in CUTS[1:]:

            for h in [1, 2]:

                hist, source = calibration_at(
                    cut,
                    h if scope == "horizonte" else None
                )

                assert len(hist) > 0

                r = ratios(hist, model)

                z = data.loc[
                    data.corte.eq(cut)
                    & data.h.eq(h)
                ].copy()

                F = z[model].to_numpy()
                D = z.D.to_numpy()

                for level in LEVELS:

                    lo, hi = interval_quantiles(
                        r,
                        level
                    )

                    L = F*lo
                    U = F*hi

                    assert (L >= 0).all()
                    assert (U >= L).all()

                    q = z[
                        ID + ["objetivo", "D"]
                    ].copy()

                    q["modelo"] = model
                    q["calibracion"] = scope
                    q["fuente_calibracion"] = source
                    q["n_calibracion"] = len(hist)

                    q["nominal_pct"] = 100*level

                    q["F"] = F
                    q["inferior"] = L
                    q["superior"] = U

                    q["cubierto"] = (
                        (D >= L) & (D <= U)
                    )

                    q["debajo"] = D < L
                    q["encima"] = D > U

                    q["ancho"] = U-L

                    # Interval score de Winkler.
                    # Penaliza anchura y falta de cobertura.

                    alpha = 1-level

                    q["interval_score"] = (
                        U-L
                        + (2/alpha)*np.maximum(L-D, 0)
                        + (2/alpha)*np.maximum(D-U, 0)
                    )

                    interval_frames.append(q)

intervals = pd.concat(
    interval_frames,
    ignore_index=True
)

assert len(intervals) == (
    6580 * len(MODELS)
    * len(SCOPES) * len(LEVELS)
)

interval_summary = intervals.groupby(
    ["modelo", "calibracion", "nominal_pct"]
).agg(
    n=("D", "size"),
    cobertura=("cubierto", "mean"),
    debajo=("debajo", "mean"),
    encima=("encima", "mean"),
    ancho_medio=("ancho", "mean"),
    interval_score=("interval_score", "mean")
).reset_index()

for col in [
    "cobertura",
    "debajo",
    "encima"
]:

    interval_summary[col] *= 100

interval_summary = interval_summary.sort_values(
    ["nominal_pct", "interval_score"]
)

print(
    interval_summary.loc[
        interval_summary.nominal_pct.eq(90)
    ].round(4).to_string(index=False)
)

interval_by_h = intervals.groupby(
    [
        "modelo",
        "calibracion",
        "nominal_pct",
        "h"
    ]
).agg(
    n=("D", "size"),
    cobertura=("cubierto", "mean"),
    ancho_medio=("ancho", "mean"),
    interval_score=("interval_score", "mean")
).reset_index()

interval_by_h["cobertura"] *= 100


# =====================================================
# 6. POLITICAS DE RIESGO WALK-FORWARD
# =====================================================

section("3. CALIBRACION PRUDENCIAL DE INVENTARIO")

risk_frames = []

for model in MODELS:

    for scope in SCOPES:

        for cut in CUTS[1:]:

            for h in [1, 2]:

                hist, source = calibration_at(
                    cut,
                    h if scope == "horizonte" else None
                )

                r = ratios(hist, model)

                z = data.loc[
                    data.corte.eq(cut)
                    & data.h.eq(h)
                ].copy()

                D = z.D.to_numpy()
                F = z[model].to_numpy()
                C = z.costo_unitario.to_numpy()

                for alpha in RISK_LEVELS:

                    k = minimum_k(
                        r,
                        alpha
                    )

                    Q = k*F

                    q = z[
                        ID + ["objetivo", "D"]
                    ].copy()

                    q["modelo"] = model
                    q["calibracion"] = scope
                    q["fuente_calibracion"] = source

                    q["n_calibracion"] = len(hist)

                    q["nivel_calibracion_pct"] = (
                        100*alpha
                    )

                    q["k"] = k
                    q["F"] = F
                    q["Q"] = Q

                    q["cubierto"] = Q >= D

                    q["unidades_atendidas"] = (
                        np.minimum(Q, D)
                    )

                    q["unidades_faltantes"] = (
                        np.maximum(D-Q, 0)
                    )

                    q["capital_parado"] = (
                        np.maximum(Q-D, 0)*C
                    )

                    q["costo_pedido"] = Q*C

                    risk_frames.append(q)

risk = pd.concat(
    risk_frames,
    ignore_index=True
)

assert len(risk) == (
    6580 * len(MODELS)
    * len(SCOPES) * len(RISK_LEVELS)
)

GROUP = [
    "modelo",
    "calibracion",
    "nivel_calibracion_pct"
]

risk_summary = risk.groupby(
    GROUP
).agg(
    n=("D", "size"),
    servicio_pct=("cubierto", "mean"),
    demanda=("D", "sum"),
    unidades_atendidas=("unidades_atendidas", "sum"),
    unidades_faltantes=("unidades_faltantes", "sum"),
    capital_parado=("capital_parado", "sum"),
    costo_pedido=("costo_pedido", "sum")
).reset_index()

risk_summary["servicio_pct"] *= 100

risk_summary["fill_rate_pct"] = (
    100*risk_summary.unidades_atendidas
    / risk_summary.demanda
)

risk_cuts = risk.groupby(
    GROUP + ["corte"]
).agg(
    n=("D", "size"),
    servicio_pct=("cubierto", "mean"),
    capital_parado=("capital_parado", "sum")
).reset_index()

risk_cuts["servicio_pct"] *= 100

minimum = risk_cuts.groupby(
    GROUP
).servicio_pct.min().rename(
    "peor_servicio_pct"
).reset_index()

risk_summary = risk_summary.merge(
    minimum,
    on=GROUP,
    validate="one_to_one"
)

risk_summary = risk_summary.sort_values(
    "capital_parado"
)


# =====================================================
# 7. REPRODUCCION DE LA FASE 7
# =====================================================

section("4. CONTROL DE REPRODUCIBILIDAD")

rf = risk_summary.loc[
    risk_summary.modelo.eq("random_forest_directo")
    & risk_summary.calibracion.eq("global")
    & risk_summary.nivel_calibracion_pct.eq(90)
].iloc[0]

assert abs(
    rf.servicio_pct-90.0456
) < 0.0001

assert np.isclose(
    rf.capital_parado,
    660815.1270,
    atol=0.01,
    rtol=0
)

print("PASS - Politica temporal de RF reproducida")

print(
    f"Servicio: {rf.servicio_pct:.4f}%"
)

print(
    f"Capital: ${rf.capital_parado:,.2f}"
)


# =====================================================
# 8. COMPARACION DE POLITICAS FACTIBLES
# =====================================================

section("5. POLITICAS CON SERVICIO ACUMULADO >= 90%")

feasible = risk_summary.loc[
    risk_summary.servicio_pct.ge(90)
].copy()

DISPLAY = GROUP + [
    "servicio_pct",
    "peor_servicio_pct",
    "fill_rate_pct",
    "capital_parado"
]

print(
    feasible[DISPLAY]
    .head(20)
    .round(4)
    .to_string(index=False)
)

section("6. POLITICAS CON TODOS LOS CORTES >= 90%")

robust = feasible.loc[
    feasible.peor_servicio_pct.ge(90)
].copy()

if robust.empty:

    print("Ninguna politica cumple esta restriccion.")

else:

    print(
        robust[DISPLAY]
        .head(20)
        .round(4)
        .to_string(index=False)
    )


# =====================================================
# 9. DIAGNOSTICO POR PRODUCTO
# =====================================================

section("7. RIESGO DIFERENCIADO POR PRODUCTO")

product_risk = risk.groupby(
    GROUP + ["producto"]
).agg(
    n=("D", "size"),
    servicio_pct=("cubierto", "mean"),
    capital_parado=("capital_parado", "sum"),
    unidades_faltantes=("unidades_faltantes", "sum")
).reset_index()

product_risk["servicio_pct"] *= 100

print(
    product_risk.loc[
        product_risk.modelo.eq("random_forest_directo")
        & product_risk.calibracion.eq("global")
        & product_risk.nivel_calibracion_pct.eq(90)
    ].sort_values("servicio_pct")
    .round(4)
    .to_string(index=False)
)


# =====================================================
# 10. INTERVALOS FINALES CANDIDATOS
# =====================================================

section("8. INCERTIDUMBRE DE LOS 1700 PEDIDOS FINALES")

final_intervals = []
final_risk = []

for model in MODELS:

    for scope in SCOPES:

        for h in [1, 2]:

            hist, source = calibration_at(
                FINAL_CUT,
                h if scope == "horizonte" else None
            )

            r = ratios(hist, model)

            z = final.loc[
                final.h.eq(h)
            ].copy()

            F = z[model].to_numpy()

            for level in LEVELS:

                lo, hi = interval_quantiles(
                    r,
                    level
                )

                q = z[
                    ID + ["objetivo"]
                ].copy()

                q["modelo"] = model
                q["calibracion"] = scope
                q["fuente_calibracion"] = source
                q["n_calibracion"] = len(hist)
                q["nominal_pct"] = 100*level

                q["F"] = F
                q["inferior"] = F*lo
                q["superior"] = F*hi

                final_intervals.append(q)

            for alpha in RISK_LEVELS:

                k = minimum_k(
                    r,
                    alpha
                )

                q = z[
                    ID + ["objetivo"]
                ].copy()

                q["modelo"] = model
                q["calibracion"] = scope

                q["nivel_calibracion_pct"] = (
                    100*alpha
                )

                q["k"] = k
                q["F"] = F
                q["Q_candidato"] = k*F

                final_risk.append(q)

final_intervals = pd.concat(
    final_intervals,
    ignore_index=True
)

final_risk = pd.concat(
    final_risk,
    ignore_index=True
)

final_risk = final_risk.merge(
    cost,
    on="producto",
    validate="many_to_one"
)

final_risk["inversion_candidata"] = (
    final_risk.Q_candidato
    * final_risk.costo_unitario
)

assert len(final_intervals) == (
    1700 * len(MODELS)
    * len(SCOPES) * len(LEVELS)
)

assert len(final_risk) == (
    1700 * len(MODELS)
    * len(SCOPES) * len(RISK_LEVELS)
)

final_budget = final_risk.groupby(
    GROUP
).agg(
    n=("Q_candidato", "size"),
    inversion_candidata=("inversion_candidata", "sum"),
    unidades_pedidas=("Q_candidato", "sum")
).reset_index()

print(
    final_budget.loc[
        final_budget.modelo.eq("random_forest_directo")
    ].round(4).to_string(index=False)
)

print("\nNo se conocen las demandas finales.")
print("No se puede medir el servicio final real.")
print("Estos pedidos son solamente candidatos.")


# =====================================================
# 11. EXPORTACION
# =====================================================

section("9. EXPORTACION DE RESULTADOS")

tables = {
    "08_bootstrap_pareado": bootstrap,
    "08_intervalos_validacion": intervals,
    "08_metricas_intervalos": interval_summary,
    "08_intervalos_por_horizonte": interval_by_h,
    "08_riesgo_detalle": risk,
    "08_riesgo_resumen": risk_summary,
    "08_riesgo_por_corte": risk_cuts,
    "08_riesgo_por_producto": product_risk,
    "08_politicas_factibles": feasible,
    "08_politicas_robustas": robust,
    "08_intervalos_finales": final_intervals,
    "08_pedidos_candidatos": final_risk,
    "08_presupuesto_candidato": final_budget
}

for name, table in tables.items():

    table.to_csv(
        OUT / f"{name}.csv",
        index=False
    )

    print(f"Guardado: {name}.csv")


# =====================================================
# 12. VISUALIZACIONES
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


# 12.1. Intervalos bootstrap por horizonte.

for horizon in ["global", "H1", "H2"]:

    z = bootstrap.loc[
        bootstrap.horizonte.eq(horizon)
        & bootstrap.esquema.eq("mes_objetivo")
    ].reset_index(drop=True)

    fig, ax = plt.subplots(
        figsize=(12, 6)
    )

    y = np.arange(len(z))

    ax.hlines(
        y,
        z.IC95_inferior_pp,
        z.IC95_superior_pp,
        color=BLUE,
        linewidth=2
    )

    ax.scatter(
        z.delta_observado_pp,
        y,
        color=GREEN,
        zorder=3
    )

    ax.axvline(
        0,
        color=GOLD,
        linestyle="--"
    )

    ax.set_yticks(y)

    ax.set_yticklabels(
        z.modelo_A + " vs " + z.modelo_B
    )

    ax.set_xlabel(
        "Mejora WAPE de B frente a A (pp)"
    )

    ax.set_title(
        f"Bootstrap pareado por meses - {horizon}"
    )

    savefig(
        f"08_bootstrap_{horizon}.png"
    )


# 12.2. Cobertura empirica de intervalos.

z = interval_summary.loc[
    interval_summary.nominal_pct.eq(90)
    & interval_summary.calibracion.eq("horizonte")
].sort_values("cobertura")

plt.figure(figsize=(11, 7))

plt.barh(
    z.modelo,
    z.cobertura,
    color=BLUE
)

plt.axvline(
    90,
    color=GOLD,
    linestyle="--",
    label="Cobertura nominal"
)

plt.xlabel("Cobertura empirica (%)")
plt.title("Intervalos predictivos nominales del 90%")
plt.legend()

savefig("08_cobertura_intervalos.png")


# 12.3. Frontera temporal de servicio y capital.

selected = [
    "random_forest_directo",
    "ens_neuronal",
    "ens_clasico",
    "ens_bagging",
    "media_exponencial"
]

for scope in SCOPES:

    plt.figure(figsize=(11, 6))

    for model in selected:

        z = risk_summary.loc[
            risk_summary.modelo.eq(model)
            & risk_summary.calibracion.eq(scope)
        ].sort_values(
            "nivel_calibracion_pct"
        )

        plt.plot(
            z.servicio_pct,
            z.capital_parado,
            marker="o",
            label=model
        )

    plt.axvline(
        90,
        color=GOLD,
        linestyle="--"
    )

    plt.ticklabel_format(
        style="plain",
        axis="y"
    )

    plt.xlabel("Servicio temporal obtenido (%)")
    plt.ylabel("Capital parado acumulado (USD)")

    plt.title(
        f"Frontera temporal de riesgo - {scope}"
    )

    plt.legend(fontsize=8)

    savefig(
        f"08_frontera_{scope}.png"
    )


# 12.4. Servicio del peor corte.

plt.figure(figsize=(11, 6))

for model in selected:

    z = risk_summary.loc[
        risk_summary.modelo.eq(model)
        & risk_summary.calibracion.eq("global")
    ].sort_values(
        "nivel_calibracion_pct"
    )

    plt.plot(
        z.nivel_calibracion_pct,
        z.peor_servicio_pct,
        marker="o",
        label=model
    )

plt.axhline(
    90,
    color=GOLD,
    linestyle="--"
)

plt.xlabel("Nivel de calibracion historica (%)")
plt.ylabel("Servicio del peor corte (%)")
plt.title("Robustez temporal de las politicas")
plt.legend(fontsize=8)

savefig("08_peor_corte.png")


# =====================================================
# 13. RESUMEN
# =====================================================

section("FASE 8 COMPLETADA")

print("Modelos analizados:", len(MODELS))
print("Comparaciones pareadas:", len(bootstrap))
print("Bootstrap por comparacion:", N_BOOT)
print("Remuestreos acumulados:", len(bootstrap)*N_BOOT)
print("Casos temporales por politica:", 6580)
print("Configuraciones de riesgo:", len(risk_summary))
print("Politicas con servicio >= 90%:", len(feasible))
print("Politicas con todos los cortes >= 90%:", len(robust))
print("Intervalos evaluados:", len(intervals))
print("Intervalos finales candidatos:", len(final_intervals))
print("Tablas generadas:", len(tables))
print("Figuras generadas: 7")

print("\nCONTROL METODOLOGICO")
print("1. Bootstrap pareado, no filas independientes.")
print("2. Dependencia temporal y transversal reconocida.")
print("3. Calibracion con etiquetas conocidas al corte.")
print("4. Marzo excluido por falta de errores previos.")
print("5. Respaldo global si falta historial H2.")
print("6. Cobertura nominal no equivale a cobertura real.")
print("7. Politicas comparadas sobre los mismos casos.")
print("8. Seleccion retrospectiva sigue siendo exploratoria.")
print("9. No existe garantia sobre la prueba oculta.")
print("10. Pedido definitivo todavia no generado.")

print("\nTablas:", OUT)
print("Figuras:", FIG)
