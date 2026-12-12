import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.neighbors import KNeighborsRegressor

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    HistGradientBoostingRegressor
)

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor


# ======================================================
# 1. CONFIGURACION GENERAL
# ======================================================

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
PROC = ROOT / "data/processed"
STAT = ROOT / "results/tables/statistical"

OUT = ROOT / "results/tables/machine_learning"
FIG = ROOT / "results/figures/machine_learning"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

SEED = 42
JOBS = 4

KEY = ["sucursal", "producto"]
ID = KEY + ["corte", "h"]

CUTS = pd.period_range(
    "2025-03",
    "2025-07",
    freq="M"
).astype(str).tolist()

FINAL_CUT = "2025-09"

def section(title):
    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


section("PHARMACY INTELLIGENCE LAB")
print("FASE 5 - ADVANCED MACHINE LEARNING")
print("Semilla:", SEED)
print("Hilos:", JOBS)


# ======================================================
# 2. CARGA DE LOS DATOS
# ======================================================

features = pd.read_csv(
    PROC / "03_features.csv"
)

labels = pd.read_csv(
    PROC / "03_labels.csv"
)

official = pd.read_csv(
    PROC / "03_validacion_oficial.csv"
)

final_keys = pd.read_csv(
    PROC / "03_prediccion_final.csv"
)

raw = pd.read_csv(
    RAW / "ventas_mensuales.csv"
)

cost = pd.read_csv(
    RAW / "costos_productos.csv"
)

manifest = json.loads(
    (PROC / "03_manifest.json").read_text(
        encoding="utf-8-sig"
    )
)

CAT = manifest["categorical"]

# Sustituimos la referencia anterior por
# la media exponencial de la fase 4.

NUM = [
    c for c in manifest["numeric"]
    if c != "base"
] + ["anchor_exp"]

PREDICTORS = CAT + NUM

assert len(PREDICTORS) == len(set(PREDICTORS))

FORBIDDEN = {
    "D",
    "residuo",
    "ratio_objetivo",
    "objetivo",
    "corte",
    "h_real"
}

assert not set(PREDICTORS).intersection(FORBIDDEN)

assert not features.duplicated(ID).any()

raw["periodo"] = pd.PeriodIndex(
    raw.periodo,
    freq="M"
)


# ======================================================
# 3. REFERENCIA EXPONENCIAL CAUSAL
# ======================================================

section("1. CONSTRUCCION DE LA REFERENCIA HIBRIDA")

anchors = []

for cut, group in features.groupby("corte"):

    t = pd.Period(cut, freq="M")

    hist = raw.loc[
        raw.periodo <= t
    ].copy()

    ages = t.ordinal - hist.periodo.astype("int64")

    assert (ages >= 0).all()

    hist["peso"] = 2.0 ** (-ages / 3.0)

    hist["cantidad_ponderada"] = (
        hist.cantidad * hist.peso
    )

    a = (
        hist.groupby(KEY)
        .agg(
            numerador=("cantidad_ponderada", "sum"),
            denominador=("peso", "sum")
        )
        .reset_index()
    )

    a["anchor_exp"] = (
        a.numerador / a.denominador
    )

    a["corte"] = cut

    anchors.append(
        a[KEY + ["corte", "anchor_exp"]]
    )

anchors = pd.concat(
    anchors,
    ignore_index=True
)

features = features.merge(
    anchors,
    on=KEY + ["corte"],
    how="left",
    validate="many_to_one"
)

assert features.anchor_exp.notna().all()
assert (features.anchor_exp > 0).all()

# Verificar contra las predicciones
# independientes de la fase estadistica.

stat_wide = pd.read_csv(
    STAT / "04_predicciones_multihorizonte.csv"
)

check = features[
    ID + ["anchor_exp"]
].merge(
    stat_wide[ID + ["media_exponencial"]],
    on=ID,
    validate="one_to_one"
)

assert len(check) == len(stat_wide)

assert np.allclose(
    check.anchor_exp,
    check.media_exponencial,
    rtol=1e-9,
    atol=1e-9
)

print("PASS - Referencia exponencial reproducida.")
print(f"Variables predictivas: {len(PREDICTORS)}")


# ======================================================
# 4. DATASET SUPERVISADO
# ======================================================

train = features.merge(
    labels[KEY + ["objetivo", "D"]],
    on=KEY + ["objetivo"],
    how="inner",
    validate="many_to_one"
)

train = train.loc[
    train.D.notna()
].copy()

assert len(train) == 55359
assert (train.D > 0).all()

train["target_directo"] = train.D

train["target_aditivo"] = (
    train.D - train.anchor_exp
)

train["target_multiplicativo"] = (
    train.D / train.anchor_exp
)

assert np.isfinite(
    train[
        [
            "target_directo",
            "target_aditivo",
            "target_multiplicativo"
        ]
    ].to_numpy()
).all()

print(f"Dataset supervisado: {train.shape}")


# ======================================================
# 5. PREPROCESAMIENTO
# ======================================================

def make_preprocessor():

    numeric = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        ),
        ("scaler", StandardScaler())
    ])

    categorical = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="most_frequent"
            )
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )
        )
    ])

    return ColumnTransformer(
        [
            ("num", numeric, NUM),
            ("cat", categorical, CAT)
        ],
        remainder="drop"
    )


# ======================================================
# 6. BATERIA DE ALGORITMOS
# ======================================================

FACTORIES = {

    "ridge": lambda: Ridge(
        alpha=10.0,
        solver="lsqr"
    ),

    "lasso": lambda: Lasso(
        alpha=0.03,
        max_iter=5000
    ),

    "elastic_net": lambda: ElasticNet(
        alpha=0.03,
        l1_ratio=0.5,
        max_iter=5000
    ),

    "knn": lambda: KNeighborsRegressor(
        n_neighbors=25,
        weights="distance",
        p=2,
        n_jobs=JOBS
    ),

    "random_forest": lambda: RandomForestRegressor(
        n_estimators=160,
        max_depth=14,
        min_samples_leaf=5,
        max_features=0.5,
        random_state=SEED,
        n_jobs=JOBS
    ),

    "extra_trees": lambda: ExtraTreesRegressor(
        n_estimators=160,
        max_depth=16,
        min_samples_leaf=4,
        max_features=0.7,
        random_state=SEED,
        n_jobs=JOBS
    ),

    "hgb": lambda: HistGradientBoostingRegressor(
        loss="absolute_error",
        max_iter=250,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=SEED
    ),

    "xgboost": lambda: XGBRegressor(
        objective="reg:squarederror",
        n_estimators=350,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        tree_method="hist",
        random_state=SEED,
        n_jobs=JOBS,
        verbosity=0
    ),

    "lightgbm": lambda: LGBMRegressor(
        objective="regression_l1",
        n_estimators=350,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=35,
        reg_lambda=2.0,
        colsample_bytree=0.85,
        random_state=SEED,
        n_jobs=JOBS,
        verbosity=-1
    ),

    "catboost": lambda: CatBoostRegressor(
        iterations=350,
        depth=6,
        learning_rate=0.05,
        loss_function="MAE",
        l2_leaf_reg=5.0,
        random_seed=SEED,
        thread_count=JOBS,
        verbose=False,
        allow_writing_files=False
    )
}

HYBRID = [
    "ridge",
    "hgb",
    "lightgbm",
    "catboost"
]

EXPERIMENTS = [
    (name, "directo")
    for name in FACTORIES
]

EXPERIMENTS += [
    (name, mode)
    for name in HYBRID
    for mode in ["aditivo", "multiplicativo"]
]

MODELS = [
    f"{name}_{mode}"
    for name, mode in EXPERIMENTS
]

assert len(MODELS) == 18

print(f"\nAlgoritmos: {len(FACTORIES)}")
print(f"Candidatos: {len(EXPERIMENTS)}")

for name in MODELS:
    print("  ", name)


# ======================================================
# 7. ENTRENAMIENTO TEMPORAL
# ======================================================

section("2. ENTRENAMIENTO WALK-FORWARD")

frames = []
timings = []

for cut in CUTS + [FINAL_CUT]:

    section(f"CORTE {cut}")

    # No basta con origen <= corte.
    # La etiqueta tambien debe ser conocida.

    fit = train.loc[
        train.objetivo.le(cut)
    ].copy()

    predict = features.loc[
        features.corte.eq(cut)
    ].copy()

    assert fit.objetivo.le(cut).all()
    assert fit.corte.lt(cut).all()

    assert predict.corte.eq(cut).all()

    # Preprocesamiento ajustado solo
    # con las filas de entrenamiento.

    preprocess = make_preprocessor()

    X_train = preprocess.fit_transform(
        fit[PREDICTORS]
    ).astype(np.float32)

    X_predict = preprocess.transform(
        predict[PREDICTORS]
    ).astype(np.float32)

    assert np.isfinite(X_train).all()
    assert np.isfinite(X_predict).all()

    result = predict[
        ID + ["objetivo", "h_real"]
    ].copy()

    print(f"Train: {X_train.shape}")
    print(f"Prediccion: {X_predict.shape}")

    print(
        "Ultima etiqueta de entrenamiento:",
        fit.objetivo.max()
    )

    base = predict.anchor_exp.to_numpy()

    for name, mode in EXPERIMENTS:

        model_name = f"{name}_{mode}"

        start_time = time.perf_counter()

        estimator = FACTORIES[name]()

        y_train = fit[
            f"target_{mode}"
        ].to_numpy()

        estimator.fit(
            X_train,
            y_train
        )

        output = np.asarray(
            estimator.predict(X_predict),
            dtype=float
        )

        if mode == "directo":
            forecast = output

        elif mode == "aditivo":
            forecast = base + output

        elif mode == "multiplicativo":
            forecast = base * output

        else:
            raise ValueError(mode)

        forecast = np.maximum(
            forecast,
            0.0
        )

        assert np.isfinite(forecast).all()

        result[model_name] = forecast

        elapsed = time.perf_counter()-start_time

        timings.append({
            "corte": cut,
            "modelo": model_name,
            "n_train": len(fit),
            "n_predict": len(predict),
            "segundos": elapsed,
            "pronosticos_cero": int(
                np.sum(forecast == 0)
            )
        })

        print(
            f"OK | {model_name:30s} | "
            f"{elapsed:8.2f} s | "
            f"Media={forecast.mean():.4f} | "
            f"Ceros={np.sum(forecast == 0)}",
            flush=True
        )

    frames.append(result)

    # Checkpoint de cada corte.
    # Conserva los resultados ya calculados.

    result.to_csv(
        OUT / f"05_checkpoint_{cut}.csv",
        index=False
    )

wide = pd.concat(
    frames,
    ignore_index=True
)

assert not wide.duplicated(ID).any()

pd.DataFrame(timings).to_csv(
    OUT / "05_tiempos.csv",
    index=False
)


# ======================================================
# 8. VALIDACION OFICIAL
# ======================================================

section("3. VALIDACION OFICIAL")

validation = official[
    ID + ["objetivo", "D"]
].merge(
    wide[ID + MODELS],
    on=ID,
    validate="one_to_one"
)

assert len(validation) == 8232

assert validation.groupby("h").size().to_dict() == {
    1: 6946,
    2: 1286
}

long = validation.melt(
    id_vars=ID + ["objetivo", "D"],
    value_vars=MODELS,
    var_name="modelo",
    value_name="F"
)

assert len(long) == 8232 * len(MODELS)

assert not long.duplicated(
    ID + ["modelo"]
).any()

assert np.isfinite(long.F).all()
assert (long.F >= 0).all()

print(f"Pronosticos ML: {len(long):,}")


# ======================================================
# 9. CONSOLIDACION CON ESTADISTICA CLASICA
# ======================================================

stat_long = pd.read_csv(
    STAT / "04_predicciones_oficiales.csv"
)

combined = pd.concat(
    [stat_long, long],
    ignore_index=True
)

assert not combined.duplicated(
    ID + ["modelo"]
).any()

expected_ids = pd.MultiIndex.from_frame(
    official[ID]
)

for model, g in combined.groupby("modelo"):

    actual_ids = pd.MultiIndex.from_frame(
        g[ID]
    )

    assert len(g) == 8232

    assert actual_ids.is_unique

    assert actual_ids.difference(
        expected_ids
    ).empty

print(
    f"Metodos acumulados: "
    f"{combined.modelo.nunique()}"
)

print(
    f"Pronosticos acumulados: "
    f"{len(combined):,}"
)


# ======================================================
# 10. METRICAS CONSOLIDADAS
# ======================================================

def metrics(g):

    e = g.F-g.D

    return {
        "n": len(g),
        "WAPE_pct": 100*e.abs().sum()/g.D.sum(),
        "sesgo_pct": 100*e.sum()/g.D.sum(),
        "MAE": e.abs().mean(),
        "RMSE": np.sqrt((e**2).mean()),
        "pronosticos_cero": int(g.F.eq(0).sum())
    }

rows = []
cut_rows = []

for (model, h), g in combined.groupby(
    ["modelo", "h"]
):

    rows.append({
        "modelo": model,
        "h": h,
        "familia": (
            "machine_learning"
            if model in MODELS
            else "estadistica"
        ),
        **metrics(g)
    })

    for cut, q in g.groupby("corte"):

        cut_rows.append({
            "modelo": model,
            "h": h,
            "corte": cut,
            **metrics(q)
        })

ranking = pd.DataFrame(rows).sort_values(
    ["h", "WAPE_pct"]
)

cut_metrics = pd.DataFrame(cut_rows)

section("4. RANKING CONSOLIDADO")

for h in [1, 2]:

    print(f"\nHORIZONTE H{h}")

    print(
        ranking.loc[ranking.h.eq(h)]
        .round(4)
        .to_string(index=False)
    )

section("5. GANADORES GENERALES")

winners = ranking.groupby("h").head(1)

print(
    winners.round(4).to_string(index=False)
)


# ======================================================
# 11. COMPARACION CON MEDIA EXPONENCIAL
# ======================================================

section("6. VALOR AGREGADO DEL MACHINE LEARNING")

gains = []

for h in [1, 2]:

    reference = ranking.loc[
        ranking.h.eq(h)
        & ranking.modelo.eq("media_exponencial")
    ].iloc[0]

    candidates = ranking.loc[
        ranking.h.eq(h)
        & ranking.familia.eq("machine_learning")
    ]

    for _, row in candidates.iterrows():

        improvement = (
            reference.WAPE_pct-row.WAPE_pct
        )

        gains.append({
            "modelo": row.modelo,
            "h": h,
            "WAPE_referencia": reference.WAPE_pct,
            "WAPE_modelo": row.WAPE_pct,
            "mejora_pp": improvement,
            "mejora_relativa_pct": (
                100*improvement/reference.WAPE_pct
            )
        })

gains = pd.DataFrame(gains).sort_values(
    ["h", "mejora_pp"],
    ascending=[True, False]
)

print(
    gains.round(4).to_string(index=False)
)


# ======================================================
# 12. ESTABILIDAD POR CORTE
# ======================================================

section("7. ESTABILIDAD Y ROBUSTEZ TEMPORAL")

reference_cut = (
    cut_metrics.loc[
        cut_metrics.modelo.eq("media_exponencial"),
        ["h", "corte", "WAPE_pct"]
    ]
    .rename(columns={
        "WAPE_pct": "WAPE_referencia"
    })
)

paired_metrics = cut_metrics.merge(
    reference_cut,
    on=["h", "corte"],
    validate="many_to_one"
)

paired_metrics["mejora_pp"] = (
    paired_metrics.WAPE_referencia
    - paired_metrics.WAPE_pct
)

paired_metrics["supera_referencia"] = (
    paired_metrics.mejora_pp > 1e-9
)

stability = (
    paired_metrics.groupby(["modelo", "h"])
    .agg(
        WAPE_medio=("WAPE_pct", "mean"),
        WAPE_std=("WAPE_pct", "std"),
        WAPE_min=("WAPE_pct", "min"),
        WAPE_max=("WAPE_pct", "max"),
        cortes_ganados=("supera_referencia", "sum"),
        mejora_media_pp=("mejora_pp", "mean")
    )
    .reset_index()
    .sort_values(["h", "WAPE_medio"])
)

print(
    stability.groupby("h")
    .head(10)
    .round(4)
    .to_string(index=False)
)


# ======================================================
# 13. EXPERIMENTO CONTRAFACTUAL
# ======================================================

section("8. HORIZONTE CORRECTO VS INCORRECTO")

actual_h2 = validation.loc[
    validation.h.eq(2)
].copy()

forecast_h1 = wide.loc[
    wide.h.eq(1),
    KEY + ["corte"] + MODELS
]

paired = actual_h2.merge(
    forecast_h1,
    on=KEY + ["corte"],
    suffixes=("_H2", "_H1"),
    validate="one_to_one"
)

assert len(paired) == 1286

counter_rows = []

for model in MODELS:

    D = paired.D

    correct = (
        100
        * (paired[model+"_H2"]-D).abs().sum()
        / D.sum()
    )

    wrong = (
        100
        * (paired[model+"_H1"]-D).abs().sum()
        / D.sum()
    )

    counter_rows.append({
        "modelo": model,
        "n": len(D),
        "WAPE_correcto_H2": correct,
        "WAPE_H1_aplicado_H2": wrong,
        "diferencia_pp": wrong-correct
    })

counter = pd.DataFrame(
    counter_rows
).sort_values("WAPE_correcto_H2")

print(
    counter.round(4).to_string(index=False)
)


# ======================================================
# 14. EFICIENCIA ECONOMICA
# ======================================================

section("9. RANKING ECONOMICO CONSOLIDADO")

economic_rows = []

for model, g in combined.groupby("modelo"):

    z = g.merge(
        cost,
        on="producto",
        validate="many_to_one"
    )

    assert len(z) == 8232

    D = z.D.to_numpy()
    F = z.F.to_numpy()
    C = z.costo_unitario.to_numpy()

    ratio = np.divide(
        D,
        F,
        out=np.full(len(D), np.inf),
        where=F > 0
    )

    ordered = np.sort(ratio)

    for alpha in [0.85, 0.90, 0.95]:

        required = int(
            np.ceil(alpha*len(D))
        )

        k = ordered[required-1]

        if not np.isfinite(k):

            economic_rows.append({
                "modelo": model,
                "objetivo_pct": 100*alpha,
                "factible": False
            })

            continue

        k = np.nextafter(k, np.inf)

        Q = k*F

        for _ in range(10):

            if np.sum(Q >= D) >= required:
                break

            k = np.nextafter(k, np.inf)
            Q = k*F

        assert np.sum(Q >= D) >= required

        economic_rows.append({
            "modelo": model,
            "objetivo_pct": 100*alpha,
            "factible": True,
            "k_continuo": k,
            "servicio_pct": (
                100*np.mean(Q >= D)
            ),
            "unidades_atendidas_pct": (
                100*np.minimum(Q, D).sum()/D.sum()
            ),
            "capital_parado": (
                np.maximum(Q-D, 0)*C
            ).sum()
        })

economic = pd.DataFrame(
    economic_rows
).sort_values(
    ["objetivo_pct", "capital_parado"]
)

for alpha in [85, 90, 95]:

    print(f"\nOBJETIVO DE SERVICIO: {alpha}%")

    g = economic.loc[
        economic.objetivo_pct.eq(alpha)
    ]

    print(
        g.head(12)
        .round(4)
        .to_string(index=False)
    )

    baseline = g.loc[
        g.modelo.eq("media_exponencial")
    ].iloc[0]

    feasible = g.loc[g.factible.eq(True)]

    best = feasible.iloc[0]

    saving = (
        baseline.capital_parado
        - best.capital_parado
    )

    print(
        f"Mejor candidato: {best.modelo}"
    )

    print(
        f"Ahorro frente a media exponencial: "
        f"${saving:,.2f}"
    )

    print(
        f"Reduccion relativa: "
        f"{100*saving/baseline.capital_parado:.4f}%"
    )


# ======================================================
# 15. PRONOSTICOS FINALES
# ======================================================

section("10. PRONOSTICOS PARA SEPTIEMBRE")

final = final_keys[
    ID + ["objetivo"]
].merge(
    wide[ID + MODELS],
    on=ID,
    validate="one_to_one"
)

stat_final = pd.read_csv(
    STAT / "04_pronosticos_finales.csv"
)

stat_models = sorted(
    stat_long.modelo.unique()
)

final = final.merge(
    stat_final[ID + stat_models],
    on=ID,
    validate="one_to_one"
)

assert len(final) == 1700

assert not final.duplicated(KEY).any()

assert np.isfinite(
    final[MODELS + stat_models].to_numpy()
).all()

assert final.groupby("h").size().to_dict() == {
    1: 1418,
    2: 282
}

print(
    final.groupby(["h", "objetivo"]).size()
)

print(
    f"Candidatos finales por serie: "
    f"{len(MODELS)+len(stat_models)}"
)

print("El pedido definitivo aun no se genera.")


# ======================================================
# 16. EXPORTACION
# ======================================================

section("11. EXPORTACION DE RESULTADOS")

tables = {

    "05_predicciones_multihorizonte":
        wide,

    "05_predicciones_ml":
        long,

    "05_predicciones_consolidadas":
        combined,

    "05_ranking":
        ranking,

    "05_metricas_cortes":
        cut_metrics,

    "05_mejoras_referencia":
        gains,

    "05_estabilidad":
        stability,

    "05_comparaciones_pareadas":
        paired_metrics,

    "05_contrafactual":
        counter,

    "05_economia":
        economic,

    "05_pronosticos_finales":
        final
}

for name, table in tables.items():

    table.to_csv(
        OUT / f"{name}.csv",
        index=False
    )

    print(f"Guardado: {name}.csv")


# ======================================================
# 17. FIGURAS CIENTIFICAS
# ======================================================

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.20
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
    ].sort_values(
        "WAPE_pct"
    ).head(18)

    z = z.sort_values(
        "WAPE_pct",
        ascending=False
    )

    colors = [
        GREEN if m == "media_exponencial"
        else BLUE if m in MODELS
        else GOLD
        for m in z.modelo
    ]

    ref = ranking.loc[
        ranking.h.eq(h)
        & ranking.modelo.eq("media_exponencial"),
        "WAPE_pct"
    ].iloc[0]

    plt.figure(figsize=(11, 8))

    plt.barh(
        z.modelo,
        z.WAPE_pct,
        color=colors
    )

    plt.axvline(
        ref,
        color=GREEN,
        linestyle="--",
        label="Referencia exponencial"
    )

    plt.xlabel("WAPE (%)")

    plt.title(
        f"Estadistica vs Machine Learning - H{h}"
    )

    plt.legend()

    savefig(f"05_ranking_H{h}.png")


    # Estabilidad de los mejores candidatos.

    best = ranking.loc[
        ranking.h.eq(h)
    ].head(5).modelo.tolist()

    selected = list(dict.fromkeys(
        best + ["media_exponencial"]
    ))

    plt.figure(figsize=(10, 5))

    for model in selected:

        q = cut_metrics.loc[
            cut_metrics.h.eq(h)
            & cut_metrics.modelo.eq(model)
        ].sort_values("corte")

        plt.plot(
            q.corte,
            q.WAPE_pct,
            marker="o",
            label=model
        )

    plt.ylabel("WAPE (%)")
    plt.xlabel("Corte temporal")
    plt.title(f"Robustez temporal - H{h}")
    plt.legend(fontsize=8)

    savefig(f"05_estabilidad_H{h}.png")


# Comparacion economica.

for alpha in [90, 95]:

    z = economic.loc[
        economic.objetivo_pct.eq(alpha)
        & economic.factible.eq(True)
    ].head(15)

    z = z.sort_values(
        "capital_parado",
        ascending=False
    )

    plt.figure(figsize=(11, 7))

    plt.barh(
        z.modelo,
        z.capital_parado,
        color=[
            GREEN if m == "media_exponencial"
            else BLUE
            for m in z.modelo
        ]
    )

    plt.xlabel("Capital parado acumulado (USD)")

    plt.ticklabel_format(
        style="plain",
        axis="x"
    )

    plt.title(
        f"Eficiencia economica - Servicio {alpha}%"
    )

    savefig(f"05_economia_{alpha}.png")


# Contrafactual.

z = counter.sort_values(
    "WAPE_correcto_H2"
)

x = np.arange(len(z))

plt.figure(figsize=(13, 6))

plt.bar(
    x-0.2,
    z.WAPE_correcto_H2,
    width=0.4,
    color=BLUE,
    label="H2 correcto"
)

plt.bar(
    x+0.2,
    z.WAPE_H1_aplicado_H2,
    width=0.4,
    color=GOLD,
    label="H1 aplicado a H2"
)

plt.xticks(
    x,
    z.modelo,
    rotation=65,
    ha="right"
)

plt.ylabel("WAPE (%)")

plt.title(
    "Efecto del horizonte en Machine Learning"
)

plt.legend()

savefig("05_contrafactual.png")


# ======================================================
# 18. RESUMEN
# ======================================================

section("FASE 5 COMPLETADA")

print(f"Algoritmos ML: {len(FACTORIES)}")
print(f"Candidatos ML: {len(MODELS)}")
print(f"Ajustes realizados: {len(timings)}")

print(
    f"Metodos acumulados: "
    f"{combined.modelo.nunique()}"
)

print(
    f"Pronosticos ML: {len(long):,}"
)

print(
    f"Pronosticos acumulados: "
    f"{len(combined):,}"
)

print(f"Series finales: {len(final):,}")
print("Figuras generadas: 7")

print("\nCONTROL METODOLOGICO")
print("1. Entrenamiento con etiquetas conocidas al corte.")
print("2. Imputacion y escalado independientes por corte.")
print("3. Variables futuras excluidas.")
print("4. Referencia exponencial reproducida.")
print("5. Los modelos comparten casos oficiales.")
print("6. No se emplearon datos externos.")
print("7. Hiperparametros fijos en esta bateria.")
print("8. Pronosticos negativos restringidos a cero.")
print("9. Economia exploratoria, no prueba independiente.")
print("10. Pedido definitivo todavia no seleccionado.")

print(f"\nTablas: {OUT}")
print(f"Figuras: {FIG}")
