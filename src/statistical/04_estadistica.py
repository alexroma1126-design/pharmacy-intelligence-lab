from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw"
PROC = ROOT / "data/processed"
OUT = ROOT / "results/tables/statistical"
FIG = ROOT / "results/figures/statistical"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

KEY = ["sucursal", "producto"]
ID = KEY + ["corte", "h"]

v = pd.read_csv(RAW / "ventas_mensuales.csv")
cost = pd.read_csv(RAW / "costos_productos.csv")

v["periodo"] = pd.PeriodIndex(v.periodo, freq="M")

features = pd.read_csv(PROC / "03_features.csv")
train = pd.read_csv(PROC / "03_supervisado.csv")
official = pd.read_csv(PROC / "03_validacion_oficial.csv")
final_keys = pd.read_csv(PROC / "03_prediccion_final.csv")

cuts = pd.period_range("2025-03", "2025-07", freq="M")
end = pd.Period("2025-09", freq="M")

MODELS = [
    "naive",
    "media_historica",
    "media_3m",
    "media_6m",
    "mediana_6m",
    "naive_estacional",
    "media_exponencial",
    "media_winsorizada",
    "ses",
    "holt",
    "holt_amortiguado",
    "tendencia_ols",
    "theil_sen",
    "contraccion",
    "calibracion_global",
    "calibracion_producto_mes"
]

def section(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

section("PHARMACY INTELLIGENCE LAB")
print("FASE 4 - ADVANCED STATISTICAL FORECASTING")
print(f"Metodos estadisticos: {len(MODELS)}")
print("Ajuste exclusivamente con informacion disponible al corte.")

# ======================================================
# 1. SUAVIZAMIENTO EXPONENCIAL
# ======================================================

def exponential(a, family):

    n, T = a.shape

    if family == "ses":
        grid = [
            (alpha, 0.0, 1.0)
            for alpha in [0.1, 0.3, 0.5, 0.7, 0.9]
        ]
    else:
        grid = [
            (alpha, beta, phi)
            for alpha in [0.2, 0.5, 0.8]
            for beta in [0.1, 0.3]
            for phi in (
                [1.0] if family == "holt"
                else [0.8, 0.95]
            )
        ]

    best = np.full(n, np.inf)
    forecasts = np.zeros((n, 2))

    for alpha, beta, phi in grid:

        level = np.zeros(n)
        trend = np.zeros(n)

        seen = np.zeros(n, dtype=bool)

        loss = np.zeros(n)
        count = np.zeros(n)

        for j in range(T):

            z = a[:, j]

            valid = np.isfinite(z)

            pred = level + phi * trend

            update = seen & valid
            first = (~seen) & valid

            # Error de prediccion historico.
            loss[update] += np.abs(
                z[update] - pred[update]
            )

            count[update] += 1

            new_level = np.where(
                update,
                alpha * z + (1-alpha) * pred,
                pred
            )

            new_trend = np.where(
                update,
                beta * (new_level-level)
                + (1-beta) * phi * trend,
                phi * trend
            )

            level = np.where(
                first,
                z,
                np.where(seen, new_level, 0.0)
            )

            trend = np.where(
                seen,
                new_trend,
                0.0
            )

            seen |= valid

        score = loss / np.maximum(count, 1)

        take = score < best

        best[take] = score[take]

        for h in [1, 2]:

            damping = sum(
                phi**j for j in range(1, h+1)
            )

            prediction = level + damping * trend

            forecasts[take, h-1] = prediction[take]

    return forecasts


# ======================================================
# 2. TENDENCIAS Y ESTADISTICA ROBUSTA
# ======================================================

def fit_trends(a):

    n, T = a.shape

    ols = np.empty((n, 2))
    robust = np.empty((n, 2))
    winsor = np.empty(n)

    for i, row in enumerate(a):

        x = np.flatnonzero(
            np.isfinite(row)
        ).astype(float)

        z = row[x.astype(int)]

        assert len(z) >= 3

        # Minimos cuadrados ordinarios.

        slope = (
            np.sum((x-x.mean())*(z-z.mean()))
            / np.sum((x-x.mean())**2)
        )

        intercept = z.mean() - slope*x.mean()

        # Estimador robusto Theil-Sen.

        j, k = np.triu_indices(len(x), 1)

        robust_slope = np.median(
            (z[k]-z[j]) / (x[k]-x[j])
        )

        robust_intercept = np.median(
            z-robust_slope*x
        )

        for h in [1, 2]:

            target = T-1+h

            ols[i, h-1] = (
                intercept + slope*target
            )

            robust[i, h-1] = (
                robust_intercept
                + robust_slope*target
            )

        # Media winsorizada al 10% y 90%.

        lo, hi = np.quantile(z, [0.1, 0.9])

        winsor[i] = np.clip(z, lo, hi).mean()

    return ols, robust, winsor


# ======================================================
# 3. CALIBRACION ESTADISTICA COLECTIVA
# ======================================================

def weighted_median(values, weights):

    values = np.asarray(values)
    weights = np.asarray(weights)

    idx = np.argsort(values)

    cumulative = np.cumsum(weights[idx])

    position = np.searchsorted(
        cumulative,
        weights.sum()/2
    )

    return float(values[idx[position]])


def calibration_factor(g):

    return weighted_median(
        g.D / g.media_6m,
        g.media_6m
    )


def calibrate(cut, h, products):

    # El objetivo del ejemplo historico debe
    # ser conocido al momento de realizar el ajuste.

    hist = train.loc[
        train.objetivo.le(str(cut))
        & train.h.eq(h)
        & train.media_6m.gt(0)
    ].copy()

    assert hist.objetivo.le(str(cut)).all()

    if hist.empty:
        return 1.0, np.ones(len(products))

    global_factor = calibration_factor(hist)

    hist["mes"] = (
        hist.objetivo.str[-2:].astype(int)
    )

    target_month = (cut+h).month

    factors = {}

    for product in products.unique():

        gp = hist.loc[
            hist.producto.eq(product)
        ]

        if gp.empty:
            factors[product] = global_factor
            continue

        # Contraccion hacia el factor global.

        weight_p = len(gp) / (len(gp)+100)

        fp = (
            weight_p * calibration_factor(gp)
            + (1-weight_p) * global_factor
        )

        gm = gp.loc[
            gp.mes.eq(target_month)
        ]

        if gm.empty:
            factors[product] = fp
            continue

        # Contraccion del calendario hacia producto.

        weight_m = len(gm) / (len(gm)+200)

        factors[product] = (
            weight_m * calibration_factor(gm)
            + (1-weight_m) * fp
        )

    return (
        global_factor,
        products.map(factors).to_numpy()
    )


# ======================================================
# 4. PRONOSTICO MULTIHORIZONTE POR CORTE
# ======================================================

def forecast_at_cut(cut):

    # No se utiliza ningun registro posterior al corte.

    hist = v.loc[v.periodo <= cut].copy()

    periods = pd.period_range(
        v.periodo.min(),
        cut,
        freq="M"
    )

    panel = (
        hist.pivot(
            index=KEY,
            columns="periodo",
            values="cantidad"
        )
        .reindex(columns=periods)
    )

    panel = panel.loc[
        panel.iloc[:, -6:].count(axis=1) >= 3
    ]

    a = panel.to_numpy()

    # Ajuste de modelos locales.

    ses = exponential(a, "ses")
    holt = exponential(a, "holt")
    damped = exponential(a, "damped")

    ols, robust, winsor = fit_trends(a)

    # Media exponencial: vida media de tres meses.

    T = a.shape[1]

    ages = np.arange(T-1, -1, -1)

    weights = 2.0**(-ages/3.0)

    exp_mean = (
        np.nansum(a*weights, axis=1)
        / np.sum(
            np.isfinite(a)*weights,
            axis=1
        )
    )

    local = panel.index.to_frame(index=False)

    local["media_exponencial"] = exp_mean
    local["media_winsorizada"] = winsor

    rows = []

    for h in [1, 2]:

        data = features.loc[
            features.corte.eq(str(cut))
            & features.h.eq(h)
        ].copy()

        assert len(data) == len(panel)

        loc = local.copy()

        loc["ses"] = ses[:, h-1]
        loc["holt"] = holt[:, h-1]
        loc["holt_amortiguado"] = damped[:, h-1]
        loc["tendencia_ols"] = ols[:, h-1]
        loc["theil_sen"] = robust[:, h-1]

        data = data.merge(
            loc,
            on=KEY,
            validate="one_to_one"
        )

        assert len(data) == len(panel)

        data["naive"] = data.ultima_venta

        data["media_historica"] = data.media_hist

        data["naive_estacional"] = (
            data.lag_estacional.fillna(
                data.media_6m
            )
        )

        # Contraccion estadistica heuristica.

        weight = data.n_6m / (data.n_6m+3)

        data["contraccion"] = (
            weight*data.media_6m
            + (1-weight)*data.media_hist
        )

        # La calibracion utiliza una referencia fija
        # de seis meses para ambos horizontes.

        global_factor, product_factors = calibrate(
            cut,
            h,
            data.producto
        )

        data["calibracion_global"] = (
            data.media_6m*global_factor
        )

        data["calibracion_producto_mes"] = (
            data.media_6m*product_factors
        )

        # No se permiten pronosticos negativos.

        data[MODELS] = data[MODELS].clip(lower=0)

        assert np.isfinite(
            data[MODELS].to_numpy()
        ).all()

        rows.append(
            data[
                ID
                + ["objetivo", "h_real"]
                + MODELS
            ]
        )

    return pd.concat(
        rows,
        ignore_index=True
    )


# ======================================================
# 5. VALIDACION TEMPORAL
# ======================================================

section("1. EJECUCION DE LOS MODELOS")

frames = []

for cut in list(cuts)+[end]:

    pred = forecast_at_cut(cut)

    assert not pred.duplicated(ID).any()

    frames.append(pred)

    print(
        f"Corte {cut} | "
        f"Filas: {len(pred):,} | "
        f"Metodos: {len(MODELS)}",
        flush=True
    )

wide = pd.concat(
    frames,
    ignore_index=True
)

assert not wide.duplicated(ID).any()

# Se conservan los dos horizontes para todas
# las series. Esto permite el contrafactual H2.

validation = official[
    ID + ["objetivo", "D"]
].merge(
    wide[ID+MODELS],
    on=ID,
    validate="one_to_one"
)

assert len(validation) == 8232

assert validation.groupby("h").size().to_dict() == {
    1: 6946,
    2: 1286
}

long = validation.melt(
    id_vars=ID+["objetivo", "D"],
    value_vars=MODELS,
    var_name="modelo",
    value_name="F"
)

assert len(long) == 8232*len(MODELS)

assert not long.duplicated(
    ID+["modelo"]
).any()


# ======================================================
# 6. METRICAS PREDICTIVAS
# ======================================================

def metrics(g):

    error = g.F-g.D

    return {
        "n": len(g),
        "WAPE_pct": 100*error.abs().sum()/g.D.sum(),
        "sesgo_pct": 100*error.sum()/g.D.sum(),
        "MAE": error.abs().mean(),
        "RMSE": np.sqrt((error**2).mean()),
        "pronosticos_cero": int(g.F.eq(0).sum())
    }

rows = []
cut_rows = []

for (model, h), g in long.groupby(
    ["modelo", "h"]
):

    rows.append({
        "modelo": model,
        "h": h,
        **metrics(g)
    })

    for cut, z in g.groupby("corte"):

        cut_rows.append({
            "modelo": model,
            "h": h,
            "corte": cut,
            **metrics(z)
        })

ranking = pd.DataFrame(rows).sort_values(
    ["h", "WAPE_pct"]
)

cut_metrics = pd.DataFrame(cut_rows)

section("2. RANKING ESTADISTICO")

for h in [1, 2]:

    print(f"\nHORIZONTE {h}")

    print(
        ranking.loc[ranking.h.eq(h)]
        .round(4)
        .to_string(index=False)
    )

section("3. GANADORES POR HORIZONTE")

winners = ranking.groupby("h").head(1)

print(winners.round(4).to_string(index=False))


# ======================================================
# 7. COMPROBACION DE REFERENCIAS ORIGINALES
# ======================================================

section("4. REPRODUCCION DE LAS REFERENCIAS")

references = {
    1: ("media_6m", 26.7489),
    2: ("media_historica", 25.8843)
}

for h, (model, expected) in references.items():

    value = ranking.loc[
        ranking.h.eq(h)
        & ranking.modelo.eq(model),
        "WAPE_pct"
    ].iloc[0]

    assert abs(value-expected) < 0.0001

    best = winners.loc[
        winners.h.eq(h)
    ].iloc[0]

    gain = value-best.WAPE_pct

    print(
        f"H{h} | Referencia: {value:.4f}% | "
        f"Ganador: {best.modelo} | "
        f"WAPE: {best.WAPE_pct:.4f}%"
    )

    print(
        f"Mejora absoluta: {gain:.4f} pp | "
        f"Mejora relativa: {100*gain/value:.4f}%"
    )


# ======================================================
# 8. ESTABILIDAD POR CORTE
# ======================================================

section("5. ESTABILIDAD TEMPORAL")

stability = (
    cut_metrics.groupby(["modelo", "h"])
    .agg(
        WAPE_medio=("WAPE_pct", "mean"),
        WAPE_std=("WAPE_pct", "std"),
        WAPE_min=("WAPE_pct", "min"),
        WAPE_max=("WAPE_pct", "max")
    )
    .reset_index()
    .sort_values(["h", "WAPE_medio"])
)

print(
    stability.groupby("h")
    .head(8)
    .round(4)
    .to_string(index=False)
)


# ======================================================
# 9. EXPERIMENTO CONTRAFACTUAL DEL HORIZONTE
# ======================================================

section("6. CONTRAFACTUAL H1 VS H2")

h2 = validation.loc[
    validation.h.eq(2)
].copy()

h1 = wide.loc[
    wide.h.eq(1),
    KEY+["corte"]+MODELS
]

paired = h2.merge(
    h1,
    on=KEY+["corte"],
    suffixes=("_H2", "_H1"),
    validate="one_to_one"
)

assert len(paired) == 1286

counter_rows = []

for model in MODELS:

    d = paired.D

    wape_correct = (
        100
        * (paired[model+"_H2"]-d).abs().sum()
        / d.sum()
    )

    wape_wrong = (
        100
        * (paired[model+"_H1"]-d).abs().sum()
        / d.sum()
    )

    counter_rows.append({
        "modelo": model,
        "n": len(paired),
        "WAPE_correcto_H2": wape_correct,
        "WAPE_H1_aplicado_H2": wape_wrong,
        "diferencia_pp": wape_wrong-wape_correct
    })

counter = pd.DataFrame(
    counter_rows
).sort_values("WAPE_correcto_H2")

print(counter.round(4).to_string(index=False))


# ======================================================
# 10. COMPARACION ECONOMICA PRELIMINAR
# ======================================================

section("7. EFICIENCIA ECONOMICA POR MODELO")

economic = []

# Incluimos tambien una politica combinada
# con los ganadores de referencia de la fase 1.

mixed = long.loc[
    (
        long.h.eq(1)
        & long.modelo.eq("media_6m")
    )
    |
    (
        long.h.eq(2)
        & long.modelo.eq("media_historica")
    )
].copy()

mixed["modelo"] = "baseline_combinado"

economic_data = pd.concat(
    [long, mixed],
    ignore_index=True
)

for model, g in economic_data.groupby("modelo"):

    g = g.merge(
        cost,
        on="producto",
        validate="many_to_one"
    )

    assert len(g) == 8232

    D = g.D.to_numpy()
    F = g.F.to_numpy()
    C = g.costo_unitario.to_numpy()

    # Para D positiva y F cero,
    # ningun factor finito cubre la demanda.

    ratios = np.divide(
        D,
        F,
        out=np.full(len(D), np.inf),
        where=F > 0
    )

    for target in [0.90, 0.95]:

        required = int(
            np.ceil(target*len(D))
        )

        k = np.sort(ratios)[required-1]

        if not np.isfinite(k):

            economic.append({
                "modelo": model,
                "objetivo_pct": 100*target,
                "factible": False
            })

            continue

        # Proteccion contra redondeo numerico.

        k = np.nextafter(k, np.inf)

        Q = k*F

        for _ in range(10):

            if np.sum(Q >= D) >= required:
                break

            k = np.nextafter(k, np.inf)
            Q = k*F

        assert np.sum(Q >= D) >= required

        economic.append({
            "modelo": model,
            "objetivo_pct": 100*target,
            "factible": True,
            "k_continuo": k,
            "servicio_pct": 100*np.mean(Q >= D),
            "unidades_atendidas_pct": (
                100*np.minimum(Q, D).sum()/D.sum()
            ),
            "capital_parado": (
                np.maximum(Q-D, 0)*C
            ).sum()
        })

economic = pd.DataFrame(economic).sort_values(
    ["objetivo_pct", "capital_parado"]
)

for target in [90, 95]:

    print(f"\nOBJETIVO DE SERVICIO: {target}%")

    print(
        economic.loc[
            economic.objetivo_pct.eq(target)
        ]
        .round(4)
        .to_string(index=False)
    )


# ======================================================
# 11. PRONOSTICOS FINALES CANDIDATOS
# ======================================================

section("8. PRONOSTICOS CANDIDATOS PARA SEPTIEMBRE")

final = final_keys[
    ID+["objetivo"]
].merge(
    wide[ID+MODELS],
    on=ID,
    validate="one_to_one"
)

assert len(final) == 1700

assert not final.duplicated(KEY).any()

assert np.isfinite(
    final[MODELS].to_numpy()
).all()

print(
    final.groupby(["h", "objetivo"]).size()
)

print("\nNo se ha generado el pedido definitivo.")


# ======================================================
# 12. EXPORTACION DE RESULTADOS
# ======================================================

section("9. EXPORTACION")

tables = {
    "04_predicciones_multihorizonte": wide,
    "04_predicciones_oficiales": long,
    "04_metricas": ranking,
    "04_metricas_cortes": cut_metrics,
    "04_estabilidad": stability,
    "04_contrafactual": counter,
    "04_economia": economic,
    "04_pronosticos_finales": final
}

for filename, table in tables.items():

    table.to_csv(
        OUT / f"{filename}.csv",
        index=False
    )

    print(f"Guardado: {filename}.csv")


# ======================================================
# 13. VISUALIZACIONES CIENTIFICAS
# ======================================================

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

    g = ranking.loc[
        ranking.h.eq(h)
    ].sort_values(
        "WAPE_pct",
        ascending=False
    )

    best_name = g.iloc[-1].modelo

    colors = [
        GREEN if m == best_name else BLUE
        for m in g.modelo
    ]

    plt.figure(figsize=(10, 7))

    plt.barh(
        g.modelo,
        g.WAPE_pct,
        color=colors
    )

    plt.xlabel("WAPE (%)")

    plt.title(
        f"Laboratorio estadistico - Horizonte {h}"
    )

    savefig(f"04_ranking_H{h}.png")

    # Estabilidad de los cinco mejores candidatos.

    best_models = (
        ranking.loc[ranking.h.eq(h)]
        .head(5)
        .modelo
    )

    plt.figure(figsize=(10, 5))

    for model in best_models:

        z = cut_metrics.loc[
            cut_metrics.modelo.eq(model)
            & cut_metrics.h.eq(h)
        ].sort_values("corte")

        plt.plot(
            z.corte,
            z.WAPE_pct,
            marker="o",
            label=model
        )

    plt.ylabel("WAPE (%)")
    plt.xlabel("Corte de validacion")
    plt.title(f"Estabilidad de candidatos - H{h}")
    plt.legend(fontsize=8)

    savefig(f"04_estabilidad_H{h}.png")


# Comparacion correcta e incorrecta del horizonte.

z = counter.sort_values(
    "WAPE_correcto_H2"
)

positions = np.arange(len(z))

plt.figure(figsize=(12, 6))

plt.bar(
    positions-0.2,
    z.WAPE_correcto_H2,
    width=0.4,
    color=BLUE,
    label="Horizonte correcto H2"
)

plt.bar(
    positions+0.2,
    z.WAPE_H1_aplicado_H2,
    width=0.4,
    color=GOLD,
    label="H1 aplicado al objetivo H2"
)

plt.xticks(
    positions,
    z.modelo,
    rotation=65,
    ha="right"
)

plt.ylabel("WAPE (%)")
plt.title("Consecuencia de utilizar el horizonte incorrecto")
plt.legend()

savefig("04_contrafactual_horizonte.png")


# Ranking economico con objetivo de servicio del 90%.

z = economic.loc[
    economic.objetivo_pct.eq(90)
    & economic.factible.eq(True)
].sort_values(
    "capital_parado",
    ascending=False
)

plt.figure(figsize=(10, 7))

plt.barh(
    z.modelo,
    z.capital_parado,
    color=BLUE
)

plt.xlabel("Capital parado acumulado (USD)")

plt.ticklabel_format(
    style="plain",
    axis="x"
)

plt.title(
    "Comparacion economica con servicio minimo del 90%"
)

savefig("04_ranking_economico.png")


# ======================================================
# 14. RESUMEN FINAL
# ======================================================

section("FASE 4 COMPLETADA")

print(f"Metodos evaluados: {len(MODELS)}")
print(f"Cortes oficiales: {len(cuts)}")
print(f"Pronosticos oficiales: {len(long):,}")
print(f"Casos comparables por metodo: {len(validation):,}")
print(f"Casos contrafactuales H2: {len(paired):,}")
print(f"Series finales: {len(final):,}")
print(f"Tablas generadas: {len(tables)}")
print("Figuras generadas: 6")

print("\nCONTROL METODOLOGICO")
print("1. Ajuste local exclusivamente con datos al corte.")
print("2. Los meses ausentes no se convierten en ceros.")
print("3. Calibracion con etiquetas conocidas al corte.")
print("4. Comparacion sobre los mismos casos oficiales.")
print("5. Pronosticos negativos restringidos a cero.")
print("6. Referencias originales reproducidas.")
print("7. No se utilizaron datos externos.")
print("8. Resultados economicos exploratorios.")
print("9. Pedido final todavia no seleccionado.")

print(f"\nTablas: {OUT}")
print(f"Figuras: {FIG}")
