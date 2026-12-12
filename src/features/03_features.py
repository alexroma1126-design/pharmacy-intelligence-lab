from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"

OUT.mkdir(parents=True, exist_ok=True)

KEY = ["sucursal", "producto"]

CAT = [
    "sucursal",
    "producto",
    "categoria",
    "region",
    "laboratorio"
]

ID = KEY + ["corte", "objetivo", "h"]

v = pd.read_csv(RAW / "ventas_mensuales.csv")

v["periodo"] = pd.PeriodIndex(
    v["periodo"],
    freq="M"
)

labs = (
    pd.read_csv(RAW / "laboratorios_entrega.csv")
    .set_index("laboratorio")["dias_entrega"]
)

orders = pd.read_csv(
    RAW / "series_a_pedir.csv"
)

start = v.periodo.min()
end = v.periodo.max()

assert not v.duplicated(
    KEY + ["periodo"]
).any()

print("=" * 85)
print("PHARMACY INTELLIGENCE LAB")
print("FASE 3 - FEATURE ENGINEERING MULTIHORIZONTE")
print("=" * 85)


# =====================================================
# 1. CONSTRUCTOR CAUSAL DE VARIABLES
# =====================================================

def snapshot(data, cut):

    # Restriccion temporal fundamental
    hist = data.loc[
        data.periodo <= cut
    ].sort_values("periodo")

    cols = pd.period_range(
        start,
        cut,
        freq="M"
    )

    y = (
        hist.pivot(
            index=KEY,
            columns="periodo",
            values="cantidad"
        )
        .reindex(columns=cols)
    )

    recent = y.reindex(
        columns=pd.period_range(
            cut - 5,
            cut,
            freq="M"
        )
    )

    # Elegibilidad determinada solo por el pasado
    idx = recent.index[
        recent.count(axis=1) >= 3
    ]

    y = y.loc[idx]
    recent = recent.loc[idx]

    # Metadatos disponibles hasta el corte
    m = (
        hist.drop_duplicates(
            KEY,
            keep="last"
        )
        .set_index(KEY)
        .reindex(idx)
    )

    x = m[
        ["categoria", "region", "laboratorio"]
    ].copy()

    x["dias_entrega"] = (
        x.laboratorio.map(labs)
    )

    x["h_real"] = (
        x.dias_entrega + 29
    ) // 30

    # ---------------------------------------------
    # 1.1. Nivel historico y completitud
    # ---------------------------------------------

    x["n_hist"] = y.count(axis=1)

    x["n_6m"] = recent.count(axis=1)

    x["media_hist"] = y.mean(axis=1)

    x["ultima_venta"] = (
        y.ffill(axis=1).iloc[:, -1]
    )

    pos = np.arange(len(cols))

    obs = y.notna().to_numpy()

    x["edad_meses"] = (
        len(cols) - 1
        - np.where(
            obs,
            pos,
            len(cols)
        ).min(axis=1)
    )

    x["meses_desde_ultima"] = (
        len(cols) - 1
        - np.where(
            obs,
            pos,
            -1
        ).max(axis=1)
    )

    # ---------------------------------------------
    # 1.2. Rezagos e indicadores de ausencia
    # ---------------------------------------------

    for lag in range(12):

        period = cut - lag

        x[f"lag_{lag}"] = (
            y[period]
            if period in y.columns
            else np.nan
        )

        x[f"ausente_lag_{lag}"] = (
            x[f"lag_{lag}"]
            .isna()
            .astype(int)
        )

    # lag_0 corresponde al propio mes de corte.
    # lag_1 corresponde al mes anterior.

    # ---------------------------------------------
    # 1.3. Estadisticas moviles
    # ---------------------------------------------

    for w in [3, 6, 12]:

        a = y.iloc[:, -w:]

        x[f"media_{w}m"] = a.mean(axis=1)

        x[f"mediana_{w}m"] = a.median(axis=1)

        x[f"std_{w}m"] = a.std(axis=1)

        x[f"cv_{w}m"] = (
            x[f"std_{w}m"]
            / x[f"media_{w}m"]
        )

    # Respaldo cuando no existe informacion
    # durante los ultimos tres meses.

    x["media_3m"] = (
        x.media_3m.fillna(x.media_6m)
    )

    # ---------------------------------------------
    # 1.4. Tendencias relativas
    # ---------------------------------------------

    x["ratio_3_6"] = (
        x.media_3m / x.media_6m
    )

    x["ratio_6_hist"] = (
        x.media_6m / x.media_hist
    )

    x["ratio_ultima_hist"] = (
        x.ultima_venta / x.media_hist
    )

    # ---------------------------------------------
    # 1.5. Variables comerciales historicas
    # ---------------------------------------------

    for col in ["precio", "descuento_pct"]:

        a = (
            hist.pivot(
                index=KEY,
                columns="periodo",
                values=col
            )
            .reindex(
                index=idx,
                columns=cols
            )
        )

        x[f"{col}_ultimo"] = (
            a.ffill(axis=1).iloc[:, -1]
        )

        x[f"{col}_media_3m"] = (
            a.iloc[:, -3:].mean(axis=1)
        )

        x[f"{col}_media_6m"] = (
            a.iloc[:, -6:].mean(axis=1)
        )

    x = x.reset_index()

    # ---------------------------------------------
    # 1.6. Aprendizaje colectivo
    # ---------------------------------------------

    groups = [
        ("producto", ["producto"]),
        ("categoria", ["categoria"]),
        ("sucursal", ["sucursal"]),
        ("region_producto", ["region", "producto"])
    ]

    for name, group in groups:

        x[f"{name}_ratio_3_6"] = (
            x.groupby(group)["ratio_3_6"]
            .transform("mean")
        )

        x[f"{name}_n_series"] = (
            x.groupby(group)["ratio_3_6"]
            .transform("size")
        )

    # ---------------------------------------------
    # 1.7. Generacion multihorizonte
    # ---------------------------------------------

    result = []

    for h in [1, 2]:

        a = x.copy()

        target = cut + h

        a["corte"] = str(cut)

        a["objetivo"] = str(target)

        a["h"] = h

        # El calendario futuro es conocido
        # sin observar las ventas futuras.

        a["mes_objetivo_sin"] = np.sin(
            2 * np.pi * target.month / 12
        )

        a["mes_objetivo_cos"] = np.cos(
            2 * np.pi * target.month / 12
        )

        # Demanda del mismo mes del anio anterior,
        # solamente si ya estaba disponible.

        seasonal_period = target - 12

        a["lag_estacional"] = (
            y[seasonal_period].to_numpy()
            if seasonal_period in y.columns
            else np.nan
        )

        # Referencias ganadoras de la fase 1.
        # Seleccion exploratoria por horizonte.

        a["base"] = (
            a.media_6m
            if h == 1
            else a.media_hist
        )

        result.append(a)

    return (
        pd.concat(
            result,
            ignore_index=True
        )
        .sort_values(ID)
        .reset_index(drop=True)
    )


# =====================================================
# 2. GENERACION DEL PANEL SUPERVISADO
# =====================================================

print("\nGENERACION DE ORIGENES TEMPORALES")

origins = pd.period_range(
    start + 2,
    end,
    freq="M"
)

snapshots = []

for t in origins:

    a = snapshot(v, t)

    snapshots.append(a)

    print(
        f"Origen {t} | "
        f"Observaciones multihorizonte: {len(a):,}"
    )

features = pd.concat(
    snapshots,
    ignore_index=True
)

assert not features.duplicated(ID).any()

assert (features.base > 0).all()

assert (features.n_6m >= 3).all()

num = [
    c for c in features
    if c not in CAT + [
        "corte",
        "objetivo",
        "h_real"
    ]
]

assert not np.isinf(
    features[num].to_numpy(dtype=float)
).any()

# =====================================================
# 3. ETIQUETAS: SEPARADAS DE LAS VARIABLES
# =====================================================

labels = (
    v[KEY + ["periodo", "cantidad"]]
    .rename(columns={
        "periodo": "objetivo",
        "cantidad": "D"
    })
    .copy()
)

labels["objetivo"] = (
    labels.objetivo.astype(str)
)

full = features.merge(
    labels,
    on=KEY + ["objetivo"],
    how="left",
    validate="many_to_one"
)

# Tres objetivos alternativos de aprendizaje

# Modelo directo
# D = demanda futura

# Modelo aditivo
full["residuo"] = (
    full.D - full.base
)

# Modelo multiplicativo
full["ratio_objetivo"] = (
    full.D / full.base
)

# Nunca utilizar D, residuo o ratio_objetivo
# como variables predictivas.

train = full.loc[
    full.D.notna()
].copy()


# =====================================================
# 4. VALIDACION OFICIAL
# =====================================================

cuts = pd.period_range(
    "2025-03",
    "2025-07",
    freq="M"
).astype(str)

official = full.loc[
    full.corte.isin(cuts)
    & full.h.eq(full.h_real)
    & full.D.notna()
].copy()

assert official.groupby("h").size().to_dict() == {
    1: 6946,
    2: 1286
}

print("\n" + "=" * 85)
print("VALIDACION OFICIAL")
print("=" * 85)

print(
    official.groupby(
        ["corte", "h"]
    ).size().unstack()
)


# =====================================================
# 5. PREDICCION FINAL
# =====================================================

final = features.loc[
    features.corte.eq(str(end))
].merge(
    orders,
    on=KEY + ["laboratorio"],
    how="inner",
    validate="many_to_one"
)

final = final.loc[
    final.h.eq(final.h_real)
].copy()

assert len(final) == len(orders) == 1700

assert not final.duplicated(KEY).any()

assert final.groupby("h").size().to_dict() == {
    1: 1418,
    2: 282
}

print("\n" + "=" * 85)
print("PEDIDO FINAL")
print("=" * 85)

print(
    final.groupby(
        ["h", "objetivo"]
    ).size()
)


# =====================================================
# 6. PRUEBAS CONTRA FUGA TEMPORAL
# =====================================================

print("\n" + "=" * 85)
print("PRUEBAS DE INVARIANCIA TEMPORAL")
print("=" * 85)

for t in list(cuts) + [str(end)]:

    cut = pd.Period(t, freq="M")

    # Dataset que contiene exclusivamente
    # informacion conocida hasta el corte.

    expected = snapshot(
        v.loc[v.periodo <= cut],
        cut
    )

    # Alteracion deliberada de datos futuros.

    poisoned = v.copy()

    future = poisoned.periodo > cut

    poisoned.loc[
        future,
        [
            "cantidad",
            "precio",
            "descuento_pct",
            "ventas"
        ]
    ] = -999999.0

    # Las variables deben ser identicas incluso
    # cuando modificamos arbitrariamente el futuro.

    pd.testing.assert_frame_equal(
        snapshot(poisoned, cut),
        expected
    )

    pd.testing.assert_frame_equal(
        features.loc[
            features.corte.eq(t)
        ].reset_index(drop=True),
        expected
    )

    print(
        f"PASS - Invariancia temporal {t}"
    )


# =====================================================
# 7. AUDITORIA DE PARTICIONES TEMPORALES
# =====================================================

print("\n" + "=" * 85)
print("OBSERVACIONES DISPONIBLES PARA ENTRENAMIENTO")
print("=" * 85)

for t in list(cuts) + [str(end)]:

    a = train.loc[
        train.objetivo.le(t)
    ]

    assert (
        a.corte < a.objetivo
    ).all()

    assert (
        a.objetivo <= t
    ).all()

    print(
        f"Corte {t} | "
        f"Train H1: {(a.h == 1).sum():,} | "
        f"Train H2: {(a.h == 2).sum():,}"
    )


# =====================================================
# 8. REPRODUCCION DE LOS BASELINES
# =====================================================

print("\n" + "=" * 85)
print("REPRODUCCION DE REFERENCIAS SIMPLES")
print("=" * 85)

for h, g in official.groupby("h"):

    wape = (
        100
        * (g.D - g.base).abs().sum()
        / g.D.sum()
    )

    bias = (
        100
        * (g.base.sum() / g.D.sum() - 1)
    )

    print(
        f"H{h} | "
        f"WAPE: {wape:.4f}% | "
        f"Sesgo: {bias:.4f}%"
    )


# =====================================================
# 9. DICCIONARIO DE VARIABLES
# =====================================================

manifest = {
    "categorical": CAT,
    "numeric": num,
    "keys": ID,
    "targets": [
        "D",
        "residuo",
        "ratio_objetivo"
    ],
    "evaluation_only": [
        "h_real"
    ]
}

(OUT / "03_manifest.json").write_text(
    json.dumps(
        manifest,
        indent=2,
        ensure_ascii=False
    ),
    encoding="utf-8"
)

dictionary = pd.DataFrame({
    "variable": CAT + num,
    "tipo": (
        ["categorica"] * len(CAT)
        + ["numerica"] * len(num)
    )
})

dictionary.to_csv(
    OUT / "03_diccionario_variables.csv",
    index=False
)


# =====================================================
# 10. EXPORTACION
# =====================================================

features.to_csv(
    OUT / "03_features.csv",
    index=False
)

labels.to_csv(
    OUT / "03_labels.csv",
    index=False
)

train.to_csv(
    OUT / "03_supervisado.csv",
    index=False
)

official.to_csv(
    OUT / "03_validacion_oficial.csv",
    index=False
)

final.to_csv(
    OUT / "03_prediccion_final.csv",
    index=False
)

print("\n" + "=" * 85)
print("RESUMEN FINAL")
print("=" * 85)

print(f"Origenes temporales: {len(origins)}")
print(f"Panel de variables: {features.shape}")
print(f"Variables categoricas: {len(CAT)}")
print(f"Variables numericas: {len(num)}")
print(f"Total predictoras: {len(CAT) + len(num)}")
print(f"Dataset supervisado: {train.shape}")
print(f"Validacion oficial: {official.shape}")
print(f"Prediccion final: {final.shape}")

print("\nVARIABLES PREDICTIVAS")

for i, col in enumerate(CAT + num, 1):

    print(f"{i:02d}. {col}")

print("\nRESTRICCIONES")

print("1. No se imputaron meses desconocidos con cero.")
print("2. Las etiquetas faltantes no se inventaron.")
print("3. Los metadatos proceden del historial al corte.")
print("4. Los precios y descuentos son historicos.")
print("5. Los objetivos futuros no son predictores.")
print("6. El entrenamiento exige objetivo <= corte.")
print("7. Los horizontes oficiales se respetan.")
print("8. La imputacion y escalado se ajustaran por fold.")
print("9. Los factores de inventario no son definitivos.")

print("\nFASE 3 COMPLETADA CORRECTAMENTE")

print(f"\nResultados: {OUT}")
