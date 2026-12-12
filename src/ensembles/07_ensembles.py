from pathlib import Path
import numpy as np
import pandas as pd

from scipy import sparse as sp
from scipy.optimize import linprog

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# 1. CONFIGURACION GENERAL
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
DL = ROOT / "results/tables/deep_learning"

OUT = ROOT / "results/tables/ensembles"
FIG = ROOT / "results/figures/ensembles"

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

CORE = [
    "media_exponencial",
    "random_forest_directo",
    "extra_trees_directo",
    "lightgbm_multiplicativo",
    "catboost_multiplicativo",
    "hgb_aditivo"
]

NEURAL = [
    "mlp_multiplicativo",
    "gru_multiplicativo",
    "lstm_multiplicativo",
    "tcn_multiplicativo",
    "mlp_directo"
]

ALL = CORE + NEURAL

ENSEMBLES = [
    "ens_bagging",
    "ens_boosting",
    "ens_clasico",
    "ens_neuronal",
    "ens_mediana",
    "ens_lp_global",
    "ens_lp_horizonte",
    "ens_lp_regularizado"
]

MIN_CALIBRATION = 200
LAMBDA = 0.01

def section(title):
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


section("PHARMACY INTELLIGENCE LAB")
print("FASE 7 - MATHEMATICAL ENSEMBLE INTELLIGENCE")
print("Modelos base:", len(ALL))
print("Ensambles candidatos:", len(ENSEMBLES))
print("Regularizacion L1:", LAMBDA)


# =====================================================
# 2. CARGA Y AUDITORIA DE PREDICCIONES
# =====================================================

previous = pd.read_csv(
    DL / "06_predicciones_consolidadas.csv"
)

final = pd.read_csv(
    DL / "06_pronosticos_finales.csv"
)

cost = pd.read_csv(
    RAW / "costos_productos.csv"
)

assert previous.modelo.nunique() == 39
assert len(previous) == 321048
assert len(final) == 1700

assert not previous.duplicated(
    ID + ["modelo"]
).any()

assert not final.duplicated(KEY).any()

truth = previous[
    ID + ["objetivo", "D"]
].drop_duplicates()

assert len(truth) == 8232
assert not truth.duplicated(ID).any()

matrix = previous.pivot(
    index=ID,
    columns="modelo",
    values="F"
).reset_index()

data = truth.merge(
    matrix,
    on=ID,
    validate="one_to_one"
)

assert len(data) == 8232

assert np.isfinite(
    data[ALL].to_numpy()
).all()

assert np.isfinite(
    final[ALL].to_numpy()
).all()

assert (data[ALL] >= 0).all().all()
assert (final[ALL] >= 0).all().all()


print("\nAUDITORIA DE PRONOSTICOS CERO")

zero_audit = pd.DataFrame({
    "validacion_ceros": data[ALL].eq(0).sum(),
    "final_ceros": final[ALL].eq(0).sum(),
    "validacion_negativos": data[ALL].lt(0).sum(),
    "final_negativos": final[ALL].lt(0).sum()
})

print(zero_audit.to_string())

print("\nLos pronosticos cero son admisibles.")
print("Los pronosticos negativos estan prohibidos.")

assert zero_audit["validacion_negativos"].sum() == 0
assert zero_audit["final_negativos"].sum() == 0

zero_audit.to_csv(
    OUT / "07_auditoria_positividad.csv"
)


print("PASS - Integridad de pronosticos")
print("Casos oficiales:", len(data))
print("Series finales:", len(final))


# =====================================================
# 3. PROGRAMACION LINEAL CON REGULARIZACION L1
# =====================================================

def optimize_weights(P, D, prior, penalty=0.0):

    P = np.asarray(P, dtype=float)
    D = np.asarray(D, dtype=float)
    prior = np.asarray(prior, dtype=float)

    n, m = P.shape

    assert n > 0
    assert D.sum() > 0
    assert np.isclose(prior.sum(), 1)

    I = sp.eye(n, format="csr")
    J = sp.eye(m, format="csr")

    Znm = sp.csr_matrix((n, m))
    Zmn = sp.csr_matrix((m, n))

    # Variables: w, u, v.
    # u controla errores absolutos.
    # v controla desviaciones respecto al prior.

    A = sp.vstack([
        sp.hstack([
            sp.csr_matrix(P), -I, Znm
        ]),
        sp.hstack([
            sp.csr_matrix(-P), -I, Znm
        ]),
        sp.hstack([
            J, Zmn, -J
        ]),
        sp.hstack([
            -J, Zmn, -J
        ])
    ], format="csr")

    b = np.r_[
        D,
        -D,
        prior,
        -prior
    ]

    objective = np.r_[
        np.zeros(m),
        np.full(n, 1.0 / D.sum()),
        np.full(m, penalty)
    ]

    Aeq = sp.csr_matrix(
        np.r_[
            np.ones(m),
            np.zeros(n + m)
        ][None, :]
    )

    solution = linprog(
        objective,
        A_ub=A,
        b_ub=b,
        A_eq=Aeq,
        b_eq=[1.0],
        bounds=(0, None),
        method="highs"
    )

    if not solution.success:
        raise RuntimeError(solution.message)

    w = np.maximum(
        solution.x[:m],
        0
    )

    w /= w.sum()

    assert np.isclose(w.sum(), 1)
    assert (w >= 0).all()

    return w


# Prueba elemental del optimizador.

P_test = np.array([
    [10., 20.],
    [20., 30.],
    [30., 40.]
])

D_test = np.array([15., 25., 35.])

w_test = optimize_weights(
    P_test,
    D_test,
    np.array([0.5, 0.5])
)

assert np.allclose(
    w_test,
    [0.5, 0.5]
)

print("PASS - Prueba matematica del optimizador")


# =====================================================
# 4. PESOS INICIALES PREDEFINIDOS
# =====================================================

PRIOR_CORE = np.array([
    0.20,
    0.25,
    0.15,
    0.15,
    0.15,
    0.10
])

PRIOR_ALL = np.r_[
    0.90 * PRIOR_CORE,
    np.full(len(NEURAL), 0.10 / len(NEURAL))
]

assert np.isclose(PRIOR_CORE.sum(), 1)
assert np.isclose(PRIOR_ALL.sum(), 1)

weights_rows = []


def register_weights(
    name,
    cut,
    h,
    models,
    w,
    n,
    source
):

    for model, weight in zip(models, w):

        weights_rows.append({
            "ensamble": name,
            "corte": cut,
            "h": h,
            "modelo_base": model,
            "peso": weight,
            "n_calibracion": n,
            "origen_pesos": source
        })


def temporal_calibration(cut, h=None):

    # La demanda objetivo de cada pronostico
    # historico debe ser conocida en el corte.

    hist = data.loc[
        data.corte.lt(cut)
        & data.objetivo.le(cut)
    ].copy()

    if h is not None:
        hist = hist.loc[hist.h.eq(h)]

    assert hist.objetivo.le(cut).all()
    assert hist.corte.lt(cut).all()

    return hist


def get_weights(hist, models, prior, penalty):

    if len(hist) < MIN_CALIBRATION:

        return prior.copy(), "prior"

    w = optimize_weights(
        hist[models].to_numpy(),
        hist.D.to_numpy(),
        prior,
        penalty
    )

    return w, "LP_temporal"


# =====================================================
# 5. CONSTRUCCION DE ENSAMBLES
# =====================================================

def make_ensembles(frame, cut):

    z = frame.copy()

    # E01: bagging.

    z["ens_bagging"] = z[[
        "random_forest_directo",
        "extra_trees_directo"
    ]].mean(axis=1)

    # E02: boosting.

    z["ens_boosting"] = z[[
        "lightgbm_multiplicativo",
        "catboost_multiplicativo"
    ]].mean(axis=1)

    # E03: estadistica y ML.

    z["ens_clasico"] = (
        z[CORE].to_numpy() @ PRIOR_CORE
    )

    # E04: incorporar 10% de redes neuronales.

    z["ens_neuronal"] = (
        z[ALL].to_numpy() @ PRIOR_ALL
    )

    # E05: mediana robusta.

    z["ens_mediana"] = z[CORE].median(axis=1)

    # E06: LP global, ambos horizontes.

    hist = temporal_calibration(cut)

    w, source = get_weights(
        hist,
        CORE,
        PRIOR_CORE,
        penalty=0.0
    )

    z["ens_lp_global"] = (
        z[CORE].to_numpy() @ w
    )

    register_weights(
        "ens_lp_global",
        cut,
        "global",
        CORE,
        w,
        len(hist),
        source
    )

    # E07 y E08: optimizacion por horizonte.

    for h in [1, 2]:

        mask = z.h.eq(h)

        hist_h = temporal_calibration(cut, h)

        configurations = [
            (
                "ens_lp_horizonte",
                CORE,
                PRIOR_CORE,
                0.0
            ),
            (
                "ens_lp_regularizado",
                ALL,
                PRIOR_ALL,
                LAMBDA
            )
        ]

        for name, models, prior, penalty in configurations:

            w, source = get_weights(
                hist_h,
                models,
                prior,
                penalty
            )

            z.loc[mask, name] = (
                z.loc[mask, models].to_numpy() @ w
            )

            register_weights(
                name,
                cut,
                h,
                models,
                w,
                len(hist_h),
                source
            )

            print(
                f"{cut} | H{h} | {name} | "
                f"Calibracion={len(hist_h):,} | "
                f"Origen={source}"
            )

    assert np.isfinite(
        z[ENSEMBLES].to_numpy()
    ).all()

    assert (z[ENSEMBLES] >= 0).all().all()

    return z


# =====================================================
# 6. VALIDACION TEMPORAL
# =====================================================

section("1. ENSAMBLES WALK-FORWARD")

frames = []

for cut in CUTS:

    z = data.loc[
        data.corte.eq(cut)
    ].copy()

    pred = make_ensembles(z, cut)

    frames.append(pred)

validation = pd.concat(
    frames,
    ignore_index=True
)

assert len(validation) == 8232

assert not validation.duplicated(ID).any()

long = validation.melt(
    id_vars=ID + ["objetivo", "D"],
    value_vars=ENSEMBLES,
    var_name="modelo",
    value_name="F"
)

assert len(long) == 8232 * len(ENSEMBLES)

combined = pd.concat(
    [previous, long],
    ignore_index=True
)

assert combined.modelo.nunique() == 47

assert not combined.duplicated(
    ID + ["modelo"]
).any()

assert len(combined) == 8232 * 47


# =====================================================
# 7. METRICAS PREDICTIVAS
# =====================================================

def metrics(g):

    error = g.F - g.D

    return {
        "n": len(g),
        "WAPE_pct": (
            100 * error.abs().sum() / g.D.sum()
        ),
        "sesgo_pct": (
            100 * error.sum() / g.D.sum()
        ),
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt(
            (error ** 2).mean()
        )
    }


rows = []
global_rows = []
cut_rows = []

for model, g in combined.groupby("modelo"):

    global_rows.append({
        "modelo": model,
        **metrics(g)
    })

    for h, q in g.groupby("h"):

        rows.append({
            "modelo": model,
            "h": h,
            **metrics(q)
        })

        for cut, a in q.groupby("corte"):

            cut_rows.append({
                "modelo": model,
                "h": h,
                "corte": cut,
                **metrics(a)
            })

ranking = pd.DataFrame(rows).sort_values(
    ["h", "WAPE_pct"]
)

global_ranking = pd.DataFrame(
    global_rows
).sort_values("WAPE_pct")

cut_metrics = pd.DataFrame(cut_rows)

section("2. RANKING DE ENSAMBLES")

print(
    ranking.loc[
        ranking.modelo.isin(ENSEMBLES)
    ].round(4).to_string(index=False)
)

section("3. MEJORES MODELOS POR HORIZONTE")

print(
    ranking.groupby("h")
    .head(12)
    .round(4)
    .to_string(index=False)
)

section("4. RANKING GLOBAL")

print(
    global_ranking.head(15)
    .round(4)
    .to_string(index=False)
)


# =====================================================
# 8. ESTABILIDAD TEMPORAL
# =====================================================

ref = cut_metrics.loc[
    cut_metrics.modelo.eq("media_exponencial"),
    ["h", "corte", "WAPE_pct"]
].rename(columns={
    "WAPE_pct": "WAPE_referencia"
})

paired = cut_metrics.merge(
    ref,
    on=["h", "corte"],
    validate="many_to_one"
)

paired["mejora_pp"] = (
    paired.WAPE_referencia - paired.WAPE_pct
)

paired["gana"] = paired.mejora_pp > 1e-9

stability = paired.groupby(
    ["modelo", "h"]
).agg(
    WAPE_medio=("WAPE_pct", "mean"),
    WAPE_std=("WAPE_pct", "std"),
    WAPE_min=("WAPE_pct", "min"),
    WAPE_max=("WAPE_pct", "max"),
    cortes_ganados=("gana", "sum")
).reset_index().sort_values(
    ["h", "WAPE_medio"]
)

section("5. ESTABILIDAD DE LOS ENSAMBLES")

print(
    stability.loc[
        stability.modelo.isin(ENSEMBLES)
    ].round(4).to_string(index=False)
)


# =====================================================
# 9. OPTIMO RETROSPECTIVO - SOLO DIAGNOSTICO
# =====================================================

section("6. OPTIMO RETROSPECTIVO NO INDEPENDIENTE")

oracle_rows = []

for h, z in data.groupby("h"):

    for group, models, prior in [
        ("clasico", CORE, PRIOR_CORE),
        ("con_redes", ALL, PRIOR_ALL)
    ]:

        w = optimize_weights(
            z[models].to_numpy(),
            z.D.to_numpy(),
            prior
        )

        F = z[models].to_numpy() @ w

        wape = (
            100 * np.abs(z.D.to_numpy()-F).sum()
            / z.D.sum()
        )

        print(
            f"H{h} | {group} | "
            f"WAPE retrospectivo={wape:.4f}%"
        )

        for model, weight in zip(models, w):

            oracle_rows.append({
                "h": h,
                "grupo": group,
                "modelo_base": model,
                "peso": weight,
                "WAPE_retrospectivo_pct": wape
            })

            if weight > 1e-5:

                print(
                    f"  {model}: {100*weight:.2f}%"
                )

oracle = pd.DataFrame(oracle_rows)

# Este resultado no entra en el ranking oficial
# ni se utiliza directamente en el pedido final.


# =====================================================
# 10. OPTIMIZACION ECONOMICA
# =====================================================

def minimum_k(D, F, alpha):

    D = np.asarray(D, dtype=float)
    F = np.asarray(F, dtype=float)

    ratios = np.divide(
        D,
        F,
        out=np.full(len(D), np.inf),
        where=F > 0
    )

    required = int(
        np.ceil(alpha * len(D))
    )

    k = np.sort(ratios)[required-1]

    if not np.isfinite(k):
        return np.inf

    k = np.nextafter(k, np.inf)

    for _ in range(10):

        if np.sum(k * F >= D) >= required:
            return k

        k = np.nextafter(k, np.inf)

    raise RuntimeError("Precision numerica en k")


def economic_metrics(g, k):

    D = g.D.to_numpy()
    F = g.F.to_numpy()
    C = g.costo_unitario.to_numpy()

    Q = k * F

    return {
        "n": len(D),
        "servicio_pct": 100*np.mean(Q >= D),
        "unidades_atendidas_pct": (
            100*np.minimum(Q, D).sum()/D.sum()
        ),
        "capital_parado": (
            np.maximum(Q-D, 0)*C
        ).sum(),
        "unidades_faltantes": (
            np.maximum(D-Q, 0)
        ).sum()
    }


economic_data = combined.merge(
    cost,
    on="producto",
    validate="many_to_one"
)

assert economic_data.costo_unitario.notna().all()

economic_rows = []

for model, g in economic_data.groupby("modelo"):

    for alpha in [0.85, 0.90, 0.95]:

        k = minimum_k(
            g.D,
            g.F,
            alpha
        )

        row = {
            "modelo": model,
            "objetivo_pct": 100*alpha,
            "factible": bool(np.isfinite(k)),
            "k_continuo": k
        }

        if np.isfinite(k):
            row.update(economic_metrics(g, k))

        economic_rows.append(row)

economic = pd.DataFrame(
    economic_rows
).sort_values([
    "objetivo_pct",
    "capital_parado"
])

section("7. RANKING ECONOMICO RETROSPECTIVO")

for target in [85, 90, 95]:

    z = economic.loc[
        economic.objetivo_pct.eq(target)
    ]

    print(f"\nOBJETIVO {target}%")

    print(
        z.head(12)
        .round(4)
        .to_string(index=False)
    )

    rf = z.loc[
        z.modelo.eq("random_forest_directo")
    ].iloc[0]

    ens = z.loc[
        z.modelo.isin(ENSEMBLES)
        & z.factible
    ].iloc[0]

    saving = (
        rf.capital_parado - ens.capital_parado
    )

    print("Mejor ensamble:", ens.modelo)

    print(
        f"Ahorro frente a RF: ${saving:,.2f}"
    )

    print(
        f"Reduccion relativa: "
        f"{100*saving/rf.capital_parado:.4f}%"
    )


# =====================================================
# 11. POLITICA ECONOMICA WALK-FORWARD
# =====================================================

section("8. EVALUACION ECONOMICA TEMPORAL")

# Calcular k exclusivamente mediante errores
# anteriores con demanda conocida en el corte.

policy_models = CORE + ENSEMBLES
policy_rows = []

for model in policy_models:

    g = economic_data.loc[
        economic_data.modelo.eq(model)
    ]

    for cut in CUTS[1:]:

        calibration = g.loc[
            g.corte.lt(cut)
            & g.objetivo.le(cut)
        ]

        evaluate = g.loc[
            g.corte.eq(cut)
        ]

        assert calibration.objetivo.le(cut).all()

        for alpha in [0.90, 0.95]:

            k = minimum_k(
                calibration.D,
                calibration.F,
                alpha
            )

            assert np.isfinite(k)

            policy_rows.append({
                "modelo": model,
                "corte": cut,
                "objetivo_pct": 100*alpha,
                "n_calibracion": len(calibration),
                "k": k,
                **economic_metrics(evaluate, k)
            })

policy = pd.DataFrame(policy_rows)

policy["pedidos_cubiertos"] = (
    policy.servicio_pct * policy.n / 100
).round().astype(int)

policy_summary = policy.groupby(
    ["modelo", "objetivo_pct"]
).agg(
    n=("n", "sum"),
    pedidos_cubiertos=("pedidos_cubiertos", "sum"),
    capital_parado=("capital_parado", "sum"),
    servicio_minimo=("servicio_pct", "min")
).reset_index()

policy_summary["servicio_pct"] = (
    100 * policy_summary.pedidos_cubiertos
    / policy_summary.n
)

policy_summary = policy_summary.sort_values(
    ["objetivo_pct", "capital_parado"]
)

print(
    policy_summary.round(4)
    .to_string(index=False)
)


# =====================================================
# 12. PRONOSTICOS FINALES
# =====================================================

section("9. PRONOSTICOS CANDIDATOS FINALES")

final = make_ensembles(
    final,
    FINAL_CUT
)

assert len(final) == 1700

assert final.groupby("h").size().to_dict() == {
    1: 1418,
    2: 282
}

weights = pd.DataFrame(weights_rows)

weight_sums = weights.groupby(
    ["ensamble", "corte", "h"]
).peso.sum()

assert np.allclose(weight_sums, 1)

print("\nPESOS PARA LA PREDICCION FINAL")

print(
    weights.loc[
        weights.corte.eq(FINAL_CUT)
        & weights.peso.gt(1e-5)
    ].round(5).to_string(index=False)
)

print("Pedido definitivo todavia no seleccionado.")


# =====================================================
# 13. EXPORTACION
# =====================================================

tables = {
    "07_predicciones_ensambles": long,
    "07_predicciones_consolidadas": combined,
    "07_ranking": ranking,
    "07_ranking_global": global_ranking,
    "07_metricas_cortes": cut_metrics,
    "07_estabilidad": stability,
    "07_pesos_temporales": weights,
    "07_optimo_retrospectivo": oracle,
    "07_economia": economic,
    "07_politica_temporal": policy,
    "07_resumen_politica_temporal": policy_summary,
    "07_pronosticos_finales": final
}

for name, table in tables.items():

    table.to_csv(
        OUT / f"{name}.csv",
        index=False
    )


# =====================================================
# 14. FIGURAS CIENTIFICAS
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


for h in [1, 2]:

    z = ranking.loc[
        ranking.h.eq(h)
    ].head(18).sort_values(
        "WAPE_pct",
        ascending=False
    )

    plt.figure(figsize=(11, 8))

    plt.barh(
        z.modelo,
        z.WAPE_pct,
        color=[
            GREEN if m in ENSEMBLES
            else BLUE
            for m in z.modelo
        ]
    )

    plt.xlabel("WAPE (%)")
    plt.title(f"Ranking de ensambles - H{h}")

    savefig(f"07_ranking_H{h}.png")


    selected = (
        ranking.loc[
            ranking.h.eq(h)
            & ranking.modelo.isin(ENSEMBLES)
        ]
        .head(4)
        .modelo.tolist()
    )

    selected += [
        "media_exponencial",
        "random_forest_directo"
    ]

    plt.figure(figsize=(10, 5))

    for model in selected:

        g = cut_metrics.loc[
            cut_metrics.h.eq(h)
            & cut_metrics.modelo.eq(model)
        ].sort_values("corte")

        plt.plot(
            g.corte,
            g.WAPE_pct,
            marker="o",
            label=model
        )

    plt.xlabel("Corte temporal")
    plt.ylabel("WAPE (%)")
    plt.title(f"Robustez de ensambles - H{h}")
    plt.legend(fontsize=8)

    savefig(f"07_estabilidad_H{h}.png")


for target in [90, 95]:

    z = economic.loc[
        economic.objetivo_pct.eq(target)
        & economic.factible
    ].head(15).sort_values(
        "capital_parado",
        ascending=False
    )

    plt.figure(figsize=(11, 7))

    plt.barh(
        z.modelo,
        z.capital_parado,
        color=[
            GREEN if m in ENSEMBLES
            else BLUE
            for m in z.modelo
        ]
    )

    plt.ticklabel_format(
        style="plain",
        axis="x"
    )

    plt.xlabel("Capital parado acumulado (USD)")
    plt.title(f"Eficiencia economica - {target}%")

    savefig(f"07_economia_{target}.png")


# Evolucion temporal de pesos regularizados.

for h in [1, 2]:

    z = weights.loc[
        weights.ensamble.eq("ens_lp_regularizado")
        & weights.h.astype(str).eq(str(h))
    ]

    z = z.pivot(
        index="corte",
        columns="modelo_base",
        values="peso"
    ).fillna(0)

    z.plot(
        kind="bar",
        stacked=True,
        figsize=(12, 6),
        colormap="tab20"
    )

    plt.ylabel("Peso del modelo")
    plt.xlabel("Corte temporal")
    plt.title(f"Evolucion de pesos LP - H{h}")

    plt.legend(
        fontsize=8,
        loc="upper left",
        bbox_to_anchor=(1.01, 1)
    )

    savefig(f"07_pesos_H{h}.png")


# Capital y servicio realmente obtenidos
# mediante calibracion temporal de k.

z = policy_summary.loc[
    policy_summary.objetivo_pct.eq(90)
]

plt.figure(figsize=(11, 7))

for _, row in z.iterrows():

    color = (
        GREEN if row.modelo in ENSEMBLES
        else BLUE
    )

    plt.scatter(
        row.servicio_pct,
        row.capital_parado,
        color=color
    )

    plt.annotate(
        row.modelo,
        (row.servicio_pct, row.capital_parado),
        xytext=(4, 4),
        textcoords="offset points",
        fontsize=7
    )

plt.axvline(
    90,
    color=GOLD,
    linestyle="--"
)

plt.xlabel("Servicio obtenido (%)")
plt.ylabel("Capital parado acumulado (USD)")
plt.title("Evaluacion temporal de politicas de inventario")

savefig("07_politica_temporal.png")


# =====================================================
# 15. RESUMEN FINAL
# =====================================================

section("FASE 7 COMPLETADA")

print("Ensambles nuevos:", len(ENSEMBLES))
print("Metodos acumulados:", combined.modelo.nunique())
print("Pronosticos acumulados:", len(combined))
print("Series finales:", len(final))
print("Tablas generadas:", len(tables))
print("Figuras generadas: 9")

print("\nCONTROL METODOLOGICO")
print("1. Pesos no negativos y suma unitaria.")
print("2. LP verificado mediante prueba elemental.")
print("3. Etiquetas conocidas antes de calibrar pesos.")
print("4. Pesos iniciales cuando no existe calibracion.")
print("5. Mismos casos oficiales para todos los modelos.")
print("6. Optimo retrospectivo separado del ranking.")
print("7. Evaluacion economica temporal adicional.")
print("8. Sin datos externos.")
print("9. Pedido definitivo no generado.")

print("\nTablas:", OUT)
print("Figuras:", FIG)
