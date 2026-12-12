from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
TABLES = ROOT / "results" / "tables"
OUT = TABLES / "eda"
FIG = ROOT / "results" / "figures" / "eda"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

KEYS = ["sucursal", "producto"]

v = pd.read_csv(RAW / "ventas_mensuales.csv")
c = pd.read_csv(RAW / "costos_productos.csv")
s = pd.read_csv(RAW / "series_a_pedir.csv")

v["periodo"] = pd.PeriodIndex(v["periodo"], freq="M")

periods = pd.period_range(
    v["periodo"].min(),
    v["periodo"].max(),
    freq="M"
)

panel = (
    v.pivot(
        index=KEYS,
        columns="periodo",
        values="cantidad"
    )
    .reindex(columns=periods)
    .sort_index()
)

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

def section(title):
    print("\n" + "=" * 85)
    print(title)
    print("=" * 85)

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, bbox_inches="tight")
    plt.close()

section("PHARMACY INTELLIGENCE LAB - FASE 2")
print("ANALISIS EXPLORATORIO Y ESTADISTICO")
print("Analisis retrospectivo, no variables predictivas.")

# ==================================================
# 1. DESCOMPOSICION DE LA VARIABILIDAD
# ==================================================

section("1. DESCOMPOSICION DE LA VARIABILIDAD")

y = v["cantidad"]

grand_mean = y.mean()

series_mean = (
    v.groupby(KEYS)["cantidad"]
    .transform("mean")
)

sst = ((y - grand_mean) ** 2).sum()
ssb = ((series_mean - grand_mean) ** 2).sum()
ssw = ((y - series_mean) ** 2).sum()

assert np.isclose(sst, ssb + ssw)

variance = pd.DataFrame({
    "componente": ["entre_series", "dentro_series"],
    "suma_cuadrados": [ssb, ssw],
    "porcentaje": [
        100 * ssb / sst,
        100 * ssw / sst
    ]
})

print(variance.round(6).to_string(index=False))

variance.to_csv(
    OUT / "01_descomposicion_variabilidad.csv",
    index=False
)

plt.figure(figsize=(7, 4))

plt.bar(
    ["Entre series", "Dentro de series"],
    variance["porcentaje"],
    color=[BLUE, GOLD]
)

plt.ylabel("Porcentaje de variabilidad")
plt.title("Descomposicion de la variabilidad total")
plt.ylim(0, 100)

for i, value in enumerate(variance["porcentaje"]):
    plt.text(
        i, value + 2,
        f"{value:.2f}%",
        ha="center"
    )

savefig("01_descomposicion_variabilidad.png")

# ==================================================
# 2. CLASIFICACION DE LOS MESES AUSENTES
# ==================================================

section("2. ESTRUCTURA DE LOS MESES AUSENTES")

observed = panel.notna().to_numpy()
positions = np.arange(panel.shape[1])

first = np.where(
    observed,
    positions,
    panel.shape[1]
).min(axis=1)

last = np.where(
    observed,
    positions,
    -1
).max(axis=1)

leading = (
    (~observed)
    & (positions < first[:, None])
).sum(axis=1)

trailing = (
    (~observed)
    & (positions > last[:, None])
).sum(axis=1)

internal = (
    (~observed)
    & (positions >= first[:, None])
    & (positions <= last[:, None])
).sum(axis=1)

missing = pd.DataFrame({
    "ausentes_iniciales": leading,
    "ausentes_internos": internal,
    "ausentes_finales": trailing
}, index=panel.index)

missing["total_ausentes"] = missing.sum(axis=1)

assert missing["total_ausentes"].sum() == panel.isna().sum().sum()

print(missing.sum())
print("\nDistribucion porcentual:")

print(
    (
        100 * missing.iloc[:, :3].sum()
        / missing["total_ausentes"].sum()
    ).round(4)
)

missing.reset_index().to_csv(
    OUT / "02_estructura_ausencias.csv",
    index=False
)

plt.figure(figsize=(8, 4))

plt.bar(
    ["Iniciales", "Internos", "Finales"],
    [leading.sum(), internal.sum(), trailing.sum()],
    color=[BLUE, GOLD, GREEN]
)

plt.ylabel("Meses sin observacion")
plt.title("Clasificacion de los meses ausentes")

savefig("02_estructura_ausencias.png")

# ==================================================
# 3. VARIABILIDAD INDIVIDUAL POR SERIE
# ==================================================

section("3. VARIABILIDAD INDIVIDUAL")

stats = pd.DataFrame({
    "n": panel.count(axis=1),
    "media": panel.mean(axis=1),
    "mediana": panel.median(axis=1),
    "std": panel.std(axis=1),
    "minimo": panel.min(axis=1),
    "maximo": panel.max(axis=1)
})

stats["cv_pct"] = 100 * stats["std"] / stats["media"]

stable_sample = stats.loc[stats["n"] >= 6]

print(f"Series con 6 o mas meses: {len(stable_sample)}")

print(
    stable_sample["cv_pct"]
    .describe()
    .round(4)
)

stats.reset_index().to_csv(
    OUT / "03_estadistica_individual.csv",
    index=False
)

plt.figure(figsize=(8, 4))

plt.hist(
    stable_sample["cv_pct"].dropna(),
    bins=45,
    color=BLUE,
    edgecolor="white"
)

median_cv = stable_sample["cv_pct"].median()

plt.axvline(
    median_cv,
    color=GOLD,
    linestyle="--",
    label=f"Mediana: {median_cv:.2f}%"
)

plt.xlabel("Coeficiente de variacion (%)")
plt.ylabel("Numero de series")
plt.title("Variabilidad dentro de las series")
plt.legend()

savefig("03_variabilidad_individual.png")

# ==================================================
# 4. COMPARACION INTERANUAL EMPAREJADA
# ==================================================

section("4. COMPARACION INTERANUAL")

yoy_rows = []

for target in periods:

    previous = target - 12

    if previous not in panel.columns:
        continue

    a = panel[previous]
    b = panel[target]

    valid = a.notna() & b.notna()

    old_total = a[valid].sum()
    new_total = b[valid].sum()

    yoy_rows.append({
        "periodo": str(target),
        "periodo_previo": str(previous),
        "series_comparables": int(valid.sum()),
        "demanda_previa": old_total,
        "demanda_actual": new_total,
        "variacion_pct": 100 * (
            new_total / old_total - 1
        )
    })

yoy = pd.DataFrame(yoy_rows)

print(yoy.round(4).to_string(index=False))

yoy.to_csv(
    OUT / "04_comparacion_interanual.csv",
    index=False
)

plt.figure(figsize=(9, 4))

colors = np.where(
    yoy["variacion_pct"] >= 0,
    GREEN,
    GOLD
)

plt.bar(
    yoy["periodo"],
    yoy["variacion_pct"],
    color=colors
)

plt.axhline(0, color="black", linewidth=0.8)
plt.xticks(rotation=45)
plt.ylabel("Variacion interanual (%)")
plt.title("Demanda interanual de series comparables")

savefig("04_comparacion_interanual.png")

# ==================================================
# 5. EVOLUCION CON PANEL FIJO
# ==================================================

section("5. EVOLUCION TEMPORAL CON PANEL FIJO")

complete = panel.dropna()

monthly = pd.DataFrame({
    "periodo": periods.astype(str),
    "series_observadas": panel.count(axis=0).values,
    "media_panel_variable": panel.mean(axis=0).values,
    "media_panel_fijo": complete.mean(axis=0).values,
    "demanda_observada": panel.sum(axis=0).values
})

print(f"Series completamente observadas: {len(complete)}")
print(monthly.round(4).to_string(index=False))

monthly.to_csv(
    OUT / "05_evolucion_temporal.csv",
    index=False
)

plt.figure(figsize=(11, 4))

plt.plot(
    monthly["periodo"],
    monthly["media_panel_variable"],
    marker="o",
    color=BLUE,
    label="Panel variable"
)

plt.plot(
    monthly["periodo"],
    monthly["media_panel_fijo"],
    marker="s",
    color=GOLD,
    label="Panel fijo"
)

plt.xticks(rotation=60)
plt.ylabel("Demanda media")
plt.title("Evolucion mensual de la demanda")
plt.legend()

savefig("05_evolucion_temporal.png")

# ==================================================
# 6. COBERTURA DEL PEDIDO FINAL
# ==================================================

section("6. COBERTURA DEL PEDIDO FINAL")

final_index = pd.MultiIndex.from_frame(s[KEYS])

assert final_index.isin(panel.index).all()

final_panel = panel.reindex(final_index)

recent_count = final_panel.iloc[:, -6:].count(axis=1)

final_coverage = pd.DataFrame({
    "meses_observados": recent_count
}).reset_index()

print(recent_count.value_counts().sort_index())
print(f"Series finales: {len(final_panel)}")
print(f"Con registro en septiembre: {final_panel.iloc[:, -1].count()}")

assert (recent_count >= 3).all()

final_coverage.to_csv(
    OUT / "06_cobertura_pedido_final.csv",
    index=False
)

# ==================================================
# 7. ESTABILIDAD DE LAS REFERENCIAS SIMPLES
# ==================================================

section("7. ESTABILIDAD DE LOS MODELOS BASELINE")

pred = pd.read_csv(
    TABLES / "04_predicciones_baseline.csv"
)

cut_metrics = []

for (model, h, cut), g in pred.groupby(
    ["modelo", "h", "corte"]
):

    d = g["D"].sum()

    cut_metrics.append({
        "modelo": model,
        "h": h,
        "corte": cut,
        "n": len(g),
        "WAPE_pct": 100 * (
            (g["F"] - g["D"]).abs().sum() / d
        ),
        "sesgo_pct": 100 * (
            g["F"].sum() / d - 1
        )
    })

cut_metrics = pd.DataFrame(cut_metrics)

cut_metrics.to_csv(
    OUT / "07_metricas_por_corte.csv",
    index=False
)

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

print(stability.round(4).to_string(index=False))

stability.to_csv(
    OUT / "08_estabilidad_baseline.csv",
    index=False
)

for h in [1, 2]:

    plt.figure(figsize=(9, 5))

    subset = cut_metrics.loc[cut_metrics["h"] == h]

    for model, g in subset.groupby("modelo"):

        g = g.sort_values("corte")

        plt.plot(
            g["corte"],
            g["WAPE_pct"],
            marker="o",
            label=model
        )

    plt.ylabel("WAPE (%)")
    plt.xlabel("Corte de validacion")
    plt.title(f"Estabilidad de referencias - H{h}")
    plt.legend(fontsize=8)

    savefig(f"06_estabilidad_H{h}.png")

# ==================================================
# 8. PRIMER EXPERIMENTO ECONOMICO
# ==================================================

section("8. EXPERIMENTO ECONOMICO PRELIMINAR")

winners = {
    1: "media_6m",
    2: "media_historica"
}

best = pred.loc[
    pred["modelo"].eq(pred["h"].map(winners))
].copy()

best = best.merge(
    c,
    on="producto",
    validate="many_to_one"
)

assert len(best) == 8232

assert not best.duplicated(
    KEYS + ["corte", "h"]
).any()

assert (best["F"] > 0).all()

D = best["D"].to_numpy()
F = best["F"].to_numpy()
C = best["costo_unitario"].to_numpy()

policy_rows = []

for j in range(8, 31):

    k = j / 10

    Q = k * F

    policy_rows.append({
        "k": k,
        "n": len(Q),
        "servicio_pct": 100 * np.mean(Q >= D),
        "unidades_atendidas_pct": 100 * (
            np.minimum(Q, D).sum() / D.sum()
        ),
        "unidades_sobrantes": np.maximum(Q - D, 0).sum(),
        "unidades_faltantes": np.maximum(D - Q, 0).sum(),
        "capital_parado": (
            np.maximum(Q - D, 0) * C
        ).sum()
    })

policy = pd.DataFrame(policy_rows)

print(policy.round(4).to_string(index=False))

policy.to_csv(
    OUT / "09_politica_baseline.csv",
    index=False
)

threshold_results = {}

for target in [90, 95]:

    feasible = policy.loc[
        policy["servicio_pct"] >= target
    ]

    if feasible.empty:
        print(f"No se alcanza el objetivo {target}%")
        continue

    row = feasible.iloc[0]

    threshold_results[target] = row

    print(
        f"\nObjetivo {target}%: "
        f"k={row['k']:.1f}, "
        f"servicio={row['servicio_pct']:.4f}%, "
        f"capital=${row['capital_parado']:,.2f}"
    )

if 90 in threshold_results and 95 in threshold_results:

    c90 = threshold_results[90]["capital_parado"]
    c95 = threshold_results[95]["capital_parado"]

    extra = c95 - c90

    print(f"\nCapital adicional: ${extra:,.2f}")
    print(f"Incremento porcentual: {100 * extra / c90:.4f}%")

print(
    "\nFactor suficiente para cubrir todas "
    "las observaciones de validacion:"
)

print(f"k_max = {np.max(D / F):.6f}")

plt.figure(figsize=(9, 5))

plt.plot(
    policy["servicio_pct"],
    policy["capital_parado"],
    marker="o",
    color=BLUE
)

plt.axvline(
    90,
    color=GREEN,
    linestyle="--",
    label="Objetivo 90%"
)

plt.axvline(
    95,
    color=GOLD,
    linestyle="--",
    label="Objetivo 95%"
)

for target, row in threshold_results.items():

    plt.scatter(
        row["servicio_pct"],
        row["capital_parado"],
        s=65,
        zorder=5
    )

    plt.annotate(
        f"k={row['k']:.1f}",
        (
            row["servicio_pct"],
            row["capital_parado"]
        ),
        xytext=(-35, 12),
        textcoords="offset points"
    )

plt.ticklabel_format(
    style="plain",
    axis="y"
)

plt.xlabel("Pedidos sin faltante (%)")
plt.ylabel("Capital parado (USD)")
plt.title("Frontera preliminar de servicio y capital")
plt.legend()

savefig("07_frontera_economica_baseline.png")

section("FASE 2 COMPLETADA")

print(f"Tablas generadas: {len(list(OUT.glob('*.csv')))}")
print(f"Figuras generadas: {len(list(FIG.glob('*.png')))}")

print(f"\nTablas: {OUT}")
print(f"Figuras: {FIG}")

print("\nRESTRICCIONES METODOLOGICAS")
print("1. Los meses ausentes no equivalen a demanda cero.")
print("2. El analisis retrospectivo no se usa como feature.")
print("3. Los factores k son preliminares.")
print("4. Las ventas de prueba permanecen desconocidas.")
print("5. No se utilizaron datos externos.")
