from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "tables"

OUT.mkdir(parents=True, exist_ok=True)

files = {
    "ventas": "ventas_mensuales.csv",
    "costos": "costos_productos.csv",
    "laboratorios": "laboratorios_entrega.csv",
    "pedidos": "series_a_pedir.csv",
}

data = {
    k: pd.read_csv(RAW / filename)
    for k, filename in files.items()
}

v = data["ventas"]
c = data["costos"]
l = data["laboratorios"]
s = data["pedidos"]

v["periodo"] = pd.PeriodIndex(v["periodo"], freq="M")

keys = ["sucursal", "producto"]
series_key = keys + ["periodo"]

print("=" * 75)
print("PHARMACY INTELLIGENCE LAB")
print("FASE 1 - AUDITORIA CIENTIFICA")
print("=" * 75)

# 1. Integridad de los archivos

for name, df in data.items():
    print(f"\nARCHIVO: {name}")
    print(f"Dimensiones: {df.shape}")
    print(f"Duplicados: {df.duplicated().sum()}")
    print(f"Nulos: {df.isna().sum().sum()}")

assert not v.duplicated(series_key).any()
assert not c.duplicated("producto").any()
assert not l.duplicated("laboratorio").any()
assert not s.duplicated(keys).any()
assert (v["cantidad"] >= 0).all()
assert (c["costo_unitario"] > 0).all()
assert (l["dias_entrega"] > 0).all()

assert v["producto"].isin(c["producto"]).all()
assert s["producto"].isin(c["producto"]).all()
assert v["laboratorio"].isin(l["laboratorio"]).all()
assert s["laboratorio"].isin(l["laboratorio"]).all()

# 2. Dimensiones del problema

n_series = v.groupby(keys).ngroups
periods = pd.period_range(
    v["periodo"].min(),
    v["periodo"].max(),
    freq="M"
)

expected = n_series * len(periods)
missing = expected - len(v)

print("\nDIMENSIONES DEL PROBLEMA")
print(f"Observaciones: {len(v):,}")
print(f"Sucursales: {v.sucursal.nunique()}")
print(f"Productos: {v.producto.nunique()}")
print(f"Categorias: {v.categoria.nunique()}")
print(f"Regiones: {v.region.nunique()}")
print(f"Laboratorios: {v.laboratorio.nunique()}")
print(f"Series historicas: {n_series}")
print(f"Series del pedido final: {len(s)}")
print(f"Mes inicial: {periods.min()}")
print(f"Mes final: {periods.max()}")
print(f"Meses: {len(periods)}")
print(f"Panel teorico: {expected:,}")
print(f"Meses ausentes: {missing:,}")
print(f"Completitud: {100 * len(v) / expected:.4f}%")

# 3. Completitud por serie

coverage = (
    v.groupby(keys)
    .size()
    .rename("meses_observados")
    .reset_index()
)

coverage["meses_ausentes"] = (
    len(periods) - coverage["meses_observados"]
)

coverage["completitud_pct"] = (
    100 * coverage["meses_observados"] / len(periods)
)

print("\nDISTRIBUCION DE MESES POR SERIE")
print(coverage["meses_observados"].describe())

coverage.to_csv(
    OUT / "01_completitud_series.csv",
    index=False
)

# 4. Estadistica descriptiva

print("\nESTADISTICA DE LA DEMANDA")
print(v["cantidad"].describe())
print(f"Ceros: {(v.cantidad == 0).sum()}")
print(f"Negativos: {(v.cantidad < 0).sum()}")
print(f"Fraccionarios: {(v.cantidad % 1 != 0).sum()}")

product_stats = (
    v.groupby(["producto", "categoria"])
    .agg(
        registros=("cantidad", "size"),
        media=("cantidad", "mean"),
        mediana=("cantidad", "median"),
        desviacion=("cantidad", "std"),
        minimo=("cantidad", "min"),
        maximo=("cantidad", "max")
    )
    .reset_index()
    .merge(c, on="producto", validate="many_to_one")
)

product_stats["cv_pct"] = (
    100 * product_stats["desviacion"]
    / product_stats["media"]
)

print("\nESTADISTICA POR PRODUCTO")
print(product_stats.round(4).to_string(index=False))

product_stats.to_csv(
    OUT / "02_estadistica_productos.csv",
    index=False
)

# 5. Horizontes segun laboratorio

l["h"] = (l["dias_entrega"] + 29) // 30

print("\nHORIZONTES POR LABORATORIO")
print(l.to_string(index=False))

l.to_csv(
    OUT / "03_horizontes_laboratorios.csv",
    index=False
)

final_series = s.merge(
    l,
    on="laboratorio",
    how="left",
    validate="many_to_one"
)

assert final_series["h"].notna().all()

print("\nHORIZONTES DEL PEDIDO FINAL")
print(final_series.groupby("h").size())

# 6. Panel temporal
# Un mes ausente permanece como NaN.
# No se sustituye por cero.

panel = (
    v.pivot(
        index=keys,
        columns="periodo",
        values="cantidad"
    )
    .reindex(columns=periods)
)

metadata = (
    v[keys + ["laboratorio"]]
    .drop_duplicates()
    .merge(l, on="laboratorio", validate="many_to_one")
    .set_index(keys)
)

assert metadata.index.is_unique

# 7. Referencias predictivas
# Todos los pronosticos utilizan exclusivamente
# observaciones disponibles hasta el corte.

cuts = pd.period_range(
    "2025-03",
    "2025-07",
    freq="M"
)

predictions = []

for cut in cuts:

    history = panel.loc[:, panel.columns <= cut]

    recent = history.reindex(
        columns=pd.period_range(cut - 5, cut, freq="M")
    )

    eligible = recent.notna().sum(axis=1) >= 3

    last = history.ffill(axis=1).iloc[:, -1]
    mean_all = history.mean(axis=1)
    mean_3 = history.iloc[:, -3:].mean(axis=1)
    mean_6 = recent.mean(axis=1)
    median_6 = recent.median(axis=1)

    for h in sorted(l["h"].unique()):

        h = int(h)
        target = cut + h

        actual = panel[target]

        valid = (
            eligible
            & actual.notna()
            & metadata["h"].eq(h)
        )

        seasonal_period = target - 12

        if seasonal_period in history.columns:
            seasonal = history[seasonal_period]
        else:
            seasonal = mean_6.copy()

        forecasts = {
            "naive": last,
            "media_historica": mean_all,
            "media_3m": mean_3.fillna(mean_6),
            "media_6m": mean_6,
            "mediana_6m": median_6,
            "naive_estacional": seasonal.fillna(mean_6),
        }

        print(
            f"Corte {cut} | h={h} | "
            f"Objetivo {target} | "
            f"Series evaluadas: {valid.sum()}"
        )

        for model, forecast in forecasts.items():

            result = pd.DataFrame({
                "D": actual[valid],
                "F": forecast[valid]
            }).reset_index()

            assert result["F"].notna().all()
            assert (result["F"] >= 0).all()

            result["corte"] = str(cut)
            result["objetivo"] = str(target)
            result["h"] = h
            result["modelo"] = model

            predictions.append(result)

pred = pd.concat(predictions, ignore_index=True)

pred["error"] = pred["F"] - pred["D"]
pred["error_abs"] = pred["error"].abs()
pred["error_sq"] = pred["error"] ** 2

metrics = []

for (model, h), group in pred.groupby(["modelo", "h"]):

    demand = group["D"].sum()

    assert demand > 0

    metrics.append({
        "modelo": model,
        "h": h,
        "n": len(group),
        "WAPE_pct": 100 * group["error_abs"].sum() / demand,
        "sesgo_pct": 100 * group["error"].sum() / demand,
        "MAE": group["error_abs"].mean(),
        "RMSE": np.sqrt(group["error_sq"].mean())
    })

metrics = pd.DataFrame(metrics).sort_values(
    ["h", "WAPE_pct"]
)

print("\n" + "=" * 75)
print("PRIMERA COMPARACION DE REFERENCIAS SIMPLES")
print("=" * 75)
print(metrics.round(4).to_string(index=False))

print("\nGANADOR PRELIMINAR POR HORIZONTE")
print(
    metrics.groupby("h")
    .head(1)
    .round(4)
    .to_string(index=False)
)

pred.to_csv(
    OUT / "04_predicciones_baseline.csv",
    index=False
)

metrics.to_csv(
    OUT / "05_metricas_baseline.csv",
    index=False
)

print("\nAUDITORIA FINALIZADA CORRECTAMENTE")
print(f"Resultados guardados en: {OUT}")
