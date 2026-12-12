from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# 1. CONFIGURACION GENERAL
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
ENS = ROOT / "results/tables/ensembles"

OUT = ROOT / "results/tables/optimization_global"
FIG = ROOT / "results/figures/optimization_global"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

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

BASE_MODELS = [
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

PRIMARY = "ganadores_por_horizonte"

MODELS = BASE_MODELS + [PRIMARY]

# Cuadricula obligatoria del examen.
K_GRID = np.arange(8, 31) / 10

# Objetivos para optimizacion exacta.
TARGETS = [0.85, 0.90, 0.925, 0.95, 0.975, 0.99, 1.0]

# Cuadricula fina: incrementos de 0.25 puntos porcentuales.
ALPHAS = np.arange(360, 397) / 400


def section(title):
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


section("PHARMACY INTELLIGENCE LAB")
print("FASE 9 - GLOBAL INVENTORY OPTIMIZATION")
print("Modelos candidatos:", len(MODELS))
print("Factores oficiales:", len(K_GRID))
print("Niveles de calibracion:", len(ALPHAS))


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

assert not final.duplicated(KEY).any()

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

final = final.merge(
    cost,
    on="producto",
    validate="many_to_one"
)

assert len(data) == 8232
assert len(final) == 1700

assert data.groupby("h").size().to_dict() == {
    1: 6946,
    2: 1286
}

assert final.groupby("h").size().to_dict() == {
    1: 1418,
    2: 282
}

assert (data.D > 0).all()

for frame in [data, final]:

    assert frame.costo_unitario.notna().all()
    assert (frame.costo_unitario > 0).all()

    # Ganadores predictivos de la fase 7.

    frame[PRIMARY] = np.where(
        frame.h.eq(1),
        frame.ens_neuronal,
        frame.catboost_multiplicativo
    )

    assert np.isfinite(
        frame[MODELS].to_numpy()
    ).all()

    assert (frame[MODELS] > 0).all().all()

print("PASS - Integridad de datos")
print("PASS - Horizontes oficiales")
print("PASS - Pronosticos estrictamente positivos")
print("PASS - Costos unitarios")


# =====================================================
# 3. METRICAS ECONOMICAS Y PREDICTIVAS
# =====================================================

def evaluate(D, F, C, k):

    Q = k * F

    covered = Q >= D

    attended = np.minimum(Q, D)
    surplus = np.maximum(Q-D, 0)
    shortage = np.maximum(D-Q, 0)

    return {
        "n": len(D),
        "pedidos_cubiertos": int(covered.sum()),
        "servicio_pct": 100*covered.mean(),
        "demanda_total": D.sum(),
        "unidades_atendidas": attended.sum(),
        "fill_rate_pct": 100*attended.sum()/D.sum(),
        "unidades_sobrantes": surplus.sum(),
        "unidades_faltantes": shortage.sum(),
        "capital_parado": np.sum(surplus*C),
        "costo_pedido": np.sum(Q*C)
    }


def arrays(frame, model):

    return (
        frame.D.to_numpy(dtype=float),
        frame[model].to_numpy(dtype=float),
        frame.costo_unitario.to_numpy(dtype=float)
    )


def exact_k_count(D, F, required):

    assert 1 <= required <= len(D)

    ratios = np.divide(
        D,
        F,
        out=np.full(len(D), np.inf),
        where=F > 0
    )

    k = np.partition(
        ratios,
        required-1
    )[required-1]

    if not np.isfinite(k):
        return np.inf

    k = np.nextafter(k, np.inf)

    # Proteccion contra errores de punto flotante.

    for _ in range(100):

        if np.sum(k*F >= D) >= required:
            return float(k)

        k = np.nextafter(k, np.inf)

    raise RuntimeError(
        "No se logro ajustar la precision de k"
    )


def exact_k(D, F, alpha):

    required = int(np.ceil(alpha*len(D)))

    return exact_k_count(
        D,
        F,
        required
    )


# Prueba matematica del optimizador.

D_test = np.array([10., 20., 30., 40.])
F_test = np.array([10., 10., 10., 10.])

assert np.isclose(
    exact_k(D_test, F_test, 0.75),
    3.0
)

assert np.isclose(
    exact_k(D_test, F_test, 1.0),
    4.0
)

print("PASS - Optimizador continuo verificado")


# =====================================================
# 4. COMPARACION PREDICTIVA
# =====================================================

section("1. PRONOSTICOS CENTRALES")

prediction_rows = []

for model in MODELS:

    for scope in ["global", "H1", "H2"]:

        z = (
            data if scope == "global"
            else data.loc[data.h.eq(int(scope[-1]))]
        )

        D, F, C = arrays(z, model)

        error = F-D

        prediction_rows.append({
            "modelo": model,
            "horizonte": scope,
            "n": len(D),
            "WAPE_pct": 100*np.abs(error).sum()/D.sum(),
            "sesgo_pct": 100*error.sum()/D.sum(),
            "MAE": np.abs(error).mean(),
            "RMSE": np.sqrt(np.mean(error**2))
        })

prediction_metrics = pd.DataFrame(
    prediction_rows
).sort_values(
    ["horizonte", "WAPE_pct"]
)

print(
    prediction_metrics.loc[
        prediction_metrics.horizonte.eq("global")
    ].round(4).to_string(index=False)
)

print("\nRESULTADOS DEL MODELO PRINCIPAL")

print(
    prediction_metrics.loc[
        prediction_metrics.modelo.eq(PRIMARY)
    ].round(4).to_string(index=False)
)


# =====================================================
# 5. PARTE 3.1 - CUADRICULA OFICIAL
# =====================================================

section("2. CUADRICULA OFICIAL DEL EXAMEN")

grid_rows = []

for model in MODELS:

    D, F, C = arrays(data, model)

    for k in K_GRID:

        grid_rows.append({
            "modelo": model,
            "k": k,
            **evaluate(D, F, C, k)
        })

grid = pd.DataFrame(grid_rows)

assert len(grid) == 12*23

official_grid = grid.loc[
    grid.modelo.eq(PRIMARY)
].copy()

DISPLAY = [
    "k",
    "pedidos_cubiertos",
    "servicio_pct",
    "fill_rate_pct",
    "capital_parado"
]

print(
    official_grid[DISPLAY]
    .round(4)
    .to_string(index=False)
)

# Verificar monotonicidad.

for model, z in grid.groupby("modelo"):

    z = z.sort_values("k")

    assert (
        np.diff(z.servicio_pct) >= -1e-10
    ).all()

    assert (
        np.diff(z.capital_parado) >= -1e-8
    ).all()

print("\nPASS - Monotonicidad de servicio y capital")


# =====================================================
# 6. PARTE 3.2 - FACTORES MINIMOS
# =====================================================

section("3. FACTORES DISCRETOS MINIMOS")

discrete_rows = []

for model, z in grid.groupby("modelo"):

    for alpha in [0.90, 0.95]:

        feasible = z.loc[
            z.pedidos_cubiertos.ge(
                int(np.ceil(alpha*8232))
            )
        ].sort_values("k")

        if feasible.empty:

            discrete_rows.append({
                "modelo": model,
                "objetivo_pct": 100*alpha,
                "factible": False
            })

            continue

        row = feasible.iloc[0].to_dict()

        row["objetivo_pct"] = 100*alpha
        row["factible"] = True

        discrete_rows.append(row)

discrete = pd.DataFrame(discrete_rows)

print(
    discrete[
        [
            "modelo",
            "objetivo_pct",
            "k",
            "servicio_pct",
            "fill_rate_pct",
            "capital_parado"
        ]
    ].round(4).to_string(index=False)
)


# =====================================================
# 7. OPTIMIZACION CONTINUA
# =====================================================

section("4. OPTIMIZACION EXACTA CONTINUA")

continuous_rows = []

for model in MODELS:

    D, F, C = arrays(data, model)

    for alpha in TARGETS:

        k = exact_k(D, F, alpha)

        assert np.isfinite(k)

        row = {
            "modelo": model,
            "objetivo_pct": 100*alpha,
            "k": k,
            **evaluate(D, F, C, k)
        }

        assert row["pedidos_cubiertos"] >= int(
            np.ceil(alpha*len(D))
        )

        continuous_rows.append(row)

continuous = pd.DataFrame(
    continuous_rows
).sort_values(
    ["objetivo_pct", "capital_parado"]
)

for target in [90, 95]:

    print(f"\nOBJETIVO {target}%")

    print(
        continuous.loc[
            continuous.objetivo_pct.eq(target)
        ][
            [
                "modelo",
                "k",
                "servicio_pct",
                "fill_rate_pct",
                "capital_parado"
            ]
        ].round(4).to_string(index=False)
    )


# =====================================================
# 8. VALOR DE LA OPTIMIZACION CONTINUA
# =====================================================

section("5. FACTOR DISCRETO VS CONTINUO")

matched = discrete.loc[
    discrete.factible
].merge(
    continuous,
    on=["modelo", "objetivo_pct"],
    suffixes=("_discreto", "_continuo"),
    validate="one_to_one"
)

matched["ahorro_USD"] = (
    matched.capital_parado_discreto
    - matched.capital_parado_continuo
)

matched["ahorro_pct"] = (
    100*matched.ahorro_USD
    / matched.capital_parado_discreto
)

assert (
    matched.ahorro_USD >= -1e-6
).all()

print(
    matched[
        [
            "modelo",
            "objetivo_pct",
            "k_discreto",
            "k_continuo",
            "servicio_pct_discreto",
            "servicio_pct_continuo",
            "ahorro_USD",
            "ahorro_pct"
        ]
    ].round(4).to_string(index=False)
)


# =====================================================
# 9. PARTE 3.3 - COSTO ADICIONAL DEL 90% AL 95%
# =====================================================

section("6. COSTO ADICIONAL DE ELEVAR EL SERVICIO")

premium_rows = []

for strategy, table in [
    ("discreto", discrete.loc[discrete.factible]),
    ("continuo", continuous)
]:

    for model, z in table.groupby("modelo"):

        a = z.loc[z.objetivo_pct.eq(90)]
        b = z.loc[z.objetivo_pct.eq(95)]

        if a.empty or b.empty:
            continue

        a = a.iloc[0]
        b = b.iloc[0]

        additional = (
            b.capital_parado-a.capital_parado
        )

        premium_rows.append({
            "modelo": model,
            "estrategia": strategy,
            "k_90": a.k,
            "k_95": b.k,
            "servicio_90": a.servicio_pct,
            "servicio_95": b.servicio_pct,
            "capital_90": a.capital_parado,
            "capital_95": b.capital_parado,
            "capital_adicional": additional,
            "incremento_pct": (
                100*additional/a.capital_parado
            )
        })

premium = pd.DataFrame(premium_rows)

print(
    premium.loc[
        premium.modelo.isin([
            PRIMARY,
            "random_forest_directo",
            "ens_neuronal"
        ])
    ].round(4).to_string(index=False)
)


# =====================================================
# 10. PARTE 3.4 - FACTOR PARA SERVICIO DEL 100%
# =====================================================

section("7. FACTOR NECESARIO PARA EL 100%")

maximum_rows = []

for model in MODELS:

    D, F, C = arrays(data, model)

    ratio = D/F

    worst = int(np.argmax(ratio))

    k = exact_k(D, F, 1.0)

    result = evaluate(D, F, C, k)

    assert result["pedidos_cubiertos"] == len(D)

    row = data.iloc[worst]

    maximum_rows.append({
        "modelo": model,
        "k_100": k,
        "servicio_k_3": 100*np.mean(3*F >= D),
        "casos_faltantes_k_3": int(np.sum(3*F < D)),
        "capital_100": result["capital_parado"],
        "sucursal_extrema": row.sucursal,
        "producto_extremo": row.producto,
        "corte_extremo": row.corte,
        "demanda_extrema": D[worst],
        "pronostico_extremo": F[worst]
    })

maximum = pd.DataFrame(maximum_rows)

print(
    maximum.round(4).to_string(index=False)
)


# =====================================================
# 11. POLITICA GLOBAL CAUSAL
# =====================================================

section("8. CALIBRACION TEMPORAL DE CUADRICULA FINA")

temporal_rows = []

for model in MODELS:

    for cut in CUTS[1:]:

        hist = data.loc[
            data.corte.lt(cut)
            & data.objetivo.le(cut)
        ]

        evaluate_now = data.loc[
            data.corte.eq(cut)
        ]

        assert len(hist) > 0
        assert hist.objetivo.le(cut).all()
        assert hist.corte.lt(cut).all()

        D_cal, F_cal, _ = arrays(hist, model)

        D, F, C = arrays(evaluate_now, model)

        for alpha in ALPHAS:

            k = exact_k(
                D_cal,
                F_cal,
                alpha
            )

            temporal_rows.append({
                "modelo": model,
                "corte": cut,
                "nivel_calibracion_pct": 100*alpha,
                "n_calibracion": len(hist),
                "k": k,
                **evaluate(D, F, C, k)
            })

    print(
        f"OK - {model}",
        flush=True
    )

temporal = pd.DataFrame(temporal_rows)

assert len(temporal) == 12*4*37

GROUP = [
    "modelo",
    "nivel_calibracion_pct"
]

temporal_summary = temporal.groupby(
    GROUP
).agg(
    n=("n", "sum"),
    pedidos_cubiertos=("pedidos_cubiertos", "sum"),
    peor_servicio_pct=("servicio_pct", "min"),
    demanda_total=("demanda_total", "sum"),
    unidades_atendidas=("unidades_atendidas", "sum"),
    unidades_faltantes=("unidades_faltantes", "sum"),
    capital_parado=("capital_parado", "sum"),
    k_min=("k", "min"),
    k_max=("k", "max")
).reset_index()

temporal_summary["servicio_pct"] = (
    100*temporal_summary.pedidos_cubiertos
    / temporal_summary.n
)

temporal_summary["fill_rate_pct"] = (
    100*temporal_summary.unidades_atendidas
    / temporal_summary.demanda_total
)

assert len(temporal_summary) == 12*37
assert temporal_summary.n.eq(6580).all()

temporal_summary = temporal_summary.sort_values(
    "capital_parado"
)


# =====================================================
# 12. REPRODUCIBILIDAD DE RESULTADOS ANTERIORES
# =====================================================

section("9. CONTROL DE REPRODUCIBILIDAD")

rf = temporal_summary.loc[
    temporal_summary.modelo.eq("random_forest_directo")
    & np.isclose(
        temporal_summary.nivel_calibracion_pct,
        90
    )
].iloc[0]

assert abs(
    rf.servicio_pct - 90.0456
) < 0.0001

assert np.isclose(
    rf.capital_parado,
    660815.1270,
    rtol=0,
    atol=0.01
)

rf_retrospective = continuous.loc[
    continuous.modelo.eq("random_forest_directo")
    & continuous.objetivo_pct.eq(90)
].iloc[0]

assert np.isclose(
    rf_retrospective.capital_parado,
    796158.1674,
    rtol=0,
    atol=0.01
)

print("PASS - Capital retrospectivo RF reproducido")
print("PASS - Politica temporal RF reproducida")


# =====================================================
# 13. POLITICAS ECONOMICAS Y PRUDENCIALES
# =====================================================

section("10. POLITICAS FACTIBLES Y ROBUSTAS")

selection_rows = []

constraints = [
    ("servicio_global_90", 90, 0),
    ("servicio_global_92", 92, 0),
    ("servicio_global_95", 95, 0),
    ("peor_corte_90", 90, 90),
    ("peor_corte_91", 90, 91),
    ("peor_corte_92", 90, 92)
]

for name, global_min, worst_min in constraints:

    feasible = temporal_summary.loc[
        temporal_summary.servicio_pct.ge(global_min)
        & temporal_summary.peor_servicio_pct.ge(worst_min)
    ]

    if feasible.empty:

        print(name, "| Sin solucion factible")
        continue

    best = feasible.iloc[0].to_dict()

    best["restriccion"] = name

    selection_rows.append(best)

selection = pd.DataFrame(selection_rows)

DISPLAY_SELECTION = [
    "restriccion",
    "modelo",
    "nivel_calibracion_pct",
    "servicio_pct",
    "peor_servicio_pct",
    "fill_rate_pct",
    "capital_parado"
]

print(
    selection[DISPLAY_SELECTION]
    .round(4)
    .to_string(index=False)
)


# =====================================================
# 14. FRONTERA DE PARETO
# =====================================================

section("11. FRONTERA DE PARETO TEMPORAL")

# Una politica domina a otra si tiene:
# - menor o igual capital
# - mayor o igual servicio
# - mayor o igual servicio del peor corte
# y al menos una mejora estricta.

values = temporal_summary[
    [
        "capital_parado",
        "servicio_pct",
        "peor_servicio_pct"
    ]
].to_numpy()

# Transformamos los tres objetivos a minimizacion.
values[:, 1:] *= -1

is_pareto = np.ones(
    len(values),
    dtype=bool
)

for i in range(len(values)):

    dominates = (
        np.all(values <= values[i], axis=1)
        & np.any(values < values[i], axis=1)
    )

    is_pareto[i] = not dominates.any()

pareto = temporal_summary.loc[
    is_pareto
].copy()

print("Politicas no dominadas:", len(pareto))

print(
    pareto.loc[
        pareto.servicio_pct.ge(90)
    ][
        [
            "modelo",
            "nivel_calibracion_pct",
            "servicio_pct",
            "peor_servicio_pct",
            "capital_parado"
        ]
    ].head(25).round(4).to_string(index=False)
)


# =====================================================
# 15. PRESUPUESTO FINAL CANDIDATO
# =====================================================

section("12. FACTORES CANDIDATOS PARA SEPTIEMBRE")

budget_rows = []
candidate_frames = []

hist = data.loc[
    data.corte.lt(FINAL_CUT)
    & data.objetivo.le(FINAL_CUT)
]

assert len(hist) == 8232

for _, row in selection.iterrows():

    model = row.modelo

    alpha = (
        row.nivel_calibracion_pct/100
    )

    D, F, C = arrays(hist, model)

    k = exact_k(D, F, alpha)

    z = final[
        ID + ["objetivo", "costo_unitario"]
    ].copy()

    z["restriccion"] = row.restriccion
    z["modelo"] = model
    z["nivel_calibracion_pct"] = 100*alpha
    z["k"] = k
    z["F"] = final[model].to_numpy()
    z["Q_candidato"] = k*z.F

    z["inversion_candidata"] = (
        z.Q_candidato*z.costo_unitario
    )

    assert len(z) == 1700
    assert (z.Q_candidato >= 0).all()

    candidate_frames.append(z)

    budget_rows.append({
        "restriccion": row.restriccion,
        "modelo": model,
        "nivel_calibracion_pct": 100*alpha,
        "k_final": k,
        "n": len(z),
        "unidades_pedidas": z.Q_candidato.sum(),
        "inversion_candidata": (
            z.inversion_candidata.sum()
        ),
        "servicio_historico_pct": row.servicio_pct,
        "peor_corte_historico_pct": (
            row.peor_servicio_pct
        )
    })

budget = pd.DataFrame(budget_rows)

candidates = pd.concat(
    candidate_frames,
    ignore_index=True
)

print(
    budget.round(4).to_string(index=False)
)

print("\nLa inversion no equivale al capital parado.")
print("Las demandas finales permanecen desconocidas.")
print("No se ha generado pedidos.csv.")


# =====================================================
# 16. EXPORTACION
# =====================================================

section("13. EXPORTACION")

tables = {
    "09_metricas_predictivas": prediction_metrics,
    "09_cuadricula_completa": grid,
    "09_parte3_tabla_oficial": official_grid,
    "09_factores_discretos": discrete,
    "09_factores_continuos": continuous,
    "09_discreto_vs_continuo": matched,
    "09_costo_servicio_adicional": premium,
    "09_factor_servicio_100": maximum,
    "09_calibracion_temporal": temporal,
    "09_resumen_temporal": temporal_summary,
    "09_politicas_seleccionadas": selection,
    "09_frontera_pareto": pareto,
    "09_presupuestos_candidatos": budget,
    "09_pedidos_candidatos": candidates
}

for name, table in tables.items():

    table.to_csv(
        OUT / f"{name}.csv",
        index=False
    )

    print(f"Guardado: {name}.csv")


# =====================================================
# 17. VISUALIZACIONES CIENTIFICAS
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


# Figura 1: obligatoria del examen.

z = official_grid.sort_values("k")

plt.figure(figsize=(11, 6))

plt.plot(
    z.servicio_pct,
    z.capital_parado,
    marker="o",
    color=BLUE
)

for alpha in [90, 95]:

    plt.axvline(
        alpha,
        color=GOLD,
        linestyle="--"
    )

    q = z.loc[z.servicio_pct.ge(alpha)]

    if not q.empty:

        row = q.iloc[0]

        plt.scatter(
            row.servicio_pct,
            row.capital_parado,
            color=GREEN,
            s=90,
            zorder=3
        )

        plt.annotate(
            f"k={row.k:.1f}",
            (
                row.servicio_pct,
                row.capital_parado
            ),
            xytext=(-55, 10),
            textcoords="offset points"
        )

plt.xlabel("Pedidos sin faltante (%)")
plt.ylabel("Capital parado acumulado (USD)")
plt.title("Parte 3 - Frontera oficial de servicio y capital")
plt.ticklabel_format(style="plain", axis="y")

savefig("09_parte3_frontera_oficial.png")


# Figura 2: servicio segun factor k.

plt.figure(figsize=(11, 6))

for model in [
    PRIMARY,
    "random_forest_directo",
    "ens_neuronal",
    "media_exponencial"
]:

    z = grid.loc[
        grid.modelo.eq(model)
    ].sort_values("k")

    plt.plot(
        z.k,
        z.servicio_pct,
        marker="o",
        label=model
    )

plt.axhline(90, color=GOLD, linestyle="--")
plt.axhline(95, color=GREEN, linestyle="--")

plt.xlabel("Factor global k")
plt.ylabel("Nivel de servicio (%)")
plt.title("Sensibilidad del nivel de servicio")
plt.legend(fontsize=8)

savefig("09_servicio_factor.png")


# Figura 3: factores continuos y discretos.

z = matched.loc[
    matched.modelo.eq(PRIMARY)
].sort_values("objetivo_pct")

x = np.arange(len(z))

plt.figure(figsize=(8, 5))

plt.bar(
    x-0.18,
    z.capital_parado_discreto,
    width=0.36,
    color=BLUE,
    label="Factor discreto"
)

plt.bar(
    x+0.18,
    z.capital_parado_continuo,
    width=0.36,
    color=GREEN,
    label="Factor continuo"
)

plt.xticks(
    x,
    [f"{a:.0f}%" for a in z.objetivo_pct]
)

plt.ylabel("Capital parado (USD)")
plt.title("Optimizacion discreta frente a continua")
plt.ticklabel_format(style="plain", axis="y")
plt.legend()

savefig("09_discreto_continuo.png")


# Figura 4: robustez temporal.

selected_models = [
    PRIMARY,
    "random_forest_directo",
    "ens_neuronal",
    "ens_clasico",
    "ens_bagging"
]

plt.figure(figsize=(11, 6))

for model in selected_models:

    z = temporal_summary.loc[
        temporal_summary.modelo.eq(model)
    ].sort_values("nivel_calibracion_pct")

    plt.plot(
        z.nivel_calibracion_pct,
        z.peor_servicio_pct,
        label=model
    )

plt.axhline(
    90,
    color=GOLD,
    linestyle="--"
)

plt.xlabel("Nivel de calibracion historica (%)")
plt.ylabel("Servicio del peor corte (%)")
plt.title("Busqueda fina de robustez temporal")
plt.legend(fontsize=8)

savefig("09_robustez_temporal.png")


# Figura 5: frontera de Pareto.

plt.figure(figsize=(11, 7))

plt.scatter(
    temporal_summary.servicio_pct,
    temporal_summary.capital_parado,
    c=temporal_summary.peor_servicio_pct,
    cmap="viridis",
    alpha=0.45,
    s=25
)

plt.colorbar(
    label="Servicio del peor corte (%)"
)

plt.scatter(
    pareto.servicio_pct,
    pareto.capital_parado,
    facecolors="none",
    edgecolors=BLUE,
    s=65,
    label="No dominadas"
)

plt.axvline(
    90,
    color=GOLD,
    linestyle="--"
)

plt.xlabel("Servicio temporal acumulado (%)")
plt.ylabel("Capital parado acumulado (USD)")
plt.title("Frontera de Pareto: servicio, capital y robustez")
plt.ticklabel_format(style="plain", axis="y")
plt.legend()

savefig("09_frontera_pareto.png")


# Figura 6: alternativas seleccionadas.

z = selection.sort_values(
    "capital_parado",
    ascending=False
)

plt.figure(figsize=(11, 6))

plt.barh(
    z.restriccion,
    z.capital_parado,
    color=BLUE
)

plt.xlabel("Capital parado acumulado (USD)")
plt.title("Costo de las restricciones de servicio")
plt.ticklabel_format(style="plain", axis="x")

savefig("09_costo_robustez.png")


# =====================================================
# 18. RESUMEN FINAL
# =====================================================

section("FASE 9 COMPLETADA")

print("Modelos candidatos:", len(MODELS))
print("Factores discretos:", len(K_GRID))
print("Evaluaciones discretas:", len(grid))
print("Soluciones continuas:", len(continuous))
print("Configuraciones temporales:", len(temporal_summary))
print("Evaluaciones por corte:", len(temporal))
print("Politicas Pareto:", len(pareto))
print("Series finales:", len(final))
print("Tablas generadas:", len(tables))
print("Figuras generadas: 6")

print("\nCONTROL METODOLOGICO")
print("1. Parte 3 del examen reproducida.")
print("2. Factor unico para todas las series.")
print("3. Factores discretos y continuos diferenciados.")
print("4. Solucion matematica exacta en muestra finita.")
print("5. Calibracion con etiquetas conocidas al corte.")
print("6. Evaluaciones temporales sobre los mismos casos.")
print("7. Seleccion retrospectiva de candidatos reconocida.")
print("8. No se utilizaron datos externos.")
print("9. No se garantiza servicio futuro.")
print("10. Pedido definitivo no generado.")

print("\nTablas:", OUT)
print("Figuras:", FIG)
