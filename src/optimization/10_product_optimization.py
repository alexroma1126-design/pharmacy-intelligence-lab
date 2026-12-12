from pathlib import Path
import time

import numpy as np
import pandas as pd

from scipy.optimize import milp, Bounds, LinearConstraint
from scipy.sparse import csr_matrix

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# =====================================================
# 1. CONFIGURACION GENERAL
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
ENS = ROOT / "results/tables/ensembles"
GLOBAL = ROOT / "results/tables/optimization_global"

OUT = ROOT / "results/tables/optimization_product"
FIG = ROOT / "results/figures/optimization_product"

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

KEY = ["sucursal", "producto"]
ID = KEY + ["corte", "h"]

CUTS = [
    "2025-04",
    "2025-05",
    "2025-06",
    "2025-07"
]

FINAL_CUT = "2025-09"

PRIMARY = "ganadores_por_horizonte"

MODELS = [
    "media_exponencial",
    "random_forest_directo",
    "catboost_multiplicativo",
    "ens_neuronal",
    PRIMARY
]

ALPHAS = [
    0.90,
    0.925,
    0.95,
    0.955,
    0.9625,
    0.9675,
    0.975
]

K_MIN = 0.8
K_MAX = 3.0

K_GRID = np.arange(16, 61) / 20

MIN_PRODUCT_HISTORY = 20

TIME_LIMIT = 15.0
MIP_GAP = 1e-6

SCENARIOS = {
    "sin_piso": (0.0, 0.0),
    "producto_85": (0.85, 0.0),
    "producto_90": (0.90, 0.0),
    "categoria_90": (0.0, 0.90)
}

GROUP = [
    "modelo",
    "nivel_calibracion_pct",
    "escenario",
    "metodo"
]


def section(title):

    print("\n" + "=" * 95)
    print(title)
    print("=" * 95)


section("PHARMACY INTELLIGENCE LAB")

print("FASE 10 - PRODUCT LEVEL INVENTORY OPTIMIZATION")
print("Modelos:", len(MODELS))
print("Factores candidatos iniciales:", len(K_GRID))
print("Escenarios:", len(SCENARIOS))
print("Niveles de calibracion:", len(ALPHAS))
print("Minimo historial por producto:", MIN_PRODUCT_HISTORY)
print("Tolerancia MIP:", MIP_GAP)


# =====================================================
# 2. CARGA DE INFORMACION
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

raw = pd.read_csv(
    RAW / "ventas_mensuales.csv"
)

previous_global = pd.read_csv(
    GLOBAL / "09_resumen_temporal.csv"
)

assert len(pred) == 386904
assert pred.modelo.nunique() == 47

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

categories = raw[
    ["producto", "categoria"]
].drop_duplicates()

assert not categories.duplicated(
    "producto"
).any()

assert not cost.duplicated(
    "producto"
).any()

assert len(cost) == 17

PRODUCTS = sorted(
    cost.producto.unique()
)

metadata = cost.merge(
    categories,
    on="producto",
    validate="one_to_one"
)

assert len(metadata) == 17

CATEGORY_MAP = metadata.set_index(
    "producto"
).categoria.to_dict()

CATEGORY_GROUPS = {
    cat: sorted(g.producto.tolist())
    for cat, g in metadata.groupby("categoria")
}

assert len(CATEGORY_GROUPS) == 8

data = data.merge(
    metadata,
    on="producto",
    validate="many_to_one"
)

final = final.merge(
    metadata,
    on="producto",
    validate="many_to_one"
)

for frame in [data, final]:

    frame[PRIMARY] = np.where(
        frame.h.eq(1),
        frame.ens_neuronal,
        frame.catboost_multiplicativo
    )

    assert np.isfinite(
        frame[MODELS].to_numpy()
    ).all()

    assert (frame[MODELS] > 0).all().all()

    assert (frame.costo_unitario > 0).all()

assert len(data) == 8232
assert len(final) == 1700

assert (data.D > 0).all()

assert final.groupby("h").size().to_dict() == {
    1: 1418,
    2: 282
}

print("PASS - Integridad de predicciones")
print("PASS - Costos y categorias")
print("PASS - 17 productos y 8 categorias")


# =====================================================
# 3. FUNCIONES ECONOMICAS
# =====================================================

def required_count(alpha, n):

    return int(
        np.ceil(alpha * n - 1e-10)
    )


def exact_k(D, F, count):

    D = np.asarray(D, dtype=float)
    F = np.asarray(F, dtype=float)

    assert 0 <= count <= len(D)

    if count == 0:
        return K_MIN

    ratios = D / F

    k = np.partition(
        ratios,
        count - 1
    )[count - 1]

    k = max(
        K_MIN,
        float(k)
    )

    for _ in range(100):

        if np.sum(k * F >= D) >= count:
            return k

        k = np.nextafter(k, np.inf)

    raise RuntimeError(
        "Problema de precision numerica"
    )


def evaluate(frame, model, factors):

    z = frame[
        ID + [
            "objetivo",
            "D",
            "categoria",
            "costo_unitario"
        ]
    ].copy()

    z["F"] = frame[model].to_numpy()

    z["k"] = z.producto.map(factors)

    assert z.k.notna().all()
    assert np.isfinite(z.k).all()

    z["Q"] = z.k * z.F

    z["cubierto"] = z.Q >= z.D

    z["atendidas"] = np.minimum(
        z.Q,
        z.D
    )

    z["faltantes"] = np.maximum(
        z.D - z.Q,
        0
    )

    z["sobrantes"] = np.maximum(
        z.Q - z.D,
        0
    )

    z["capital_parado"] = (
        z.sobrantes
        * z.costo_unitario
    )

    z["costo_pedido"] = (
        z.Q
        * z.costo_unitario
    )

    return z


def metrics(z):

    return {
        "n": len(z),
        "cubiertos": int(z.cubierto.sum()),
        "servicio_pct": 100*z.cubierto.mean(),
        "demanda": z.D.sum(),
        "unidades_atendidas": z.atendidas.sum(),
        "unidades_faltantes": z.faltantes.sum(),
        "unidades_sobrantes": z.sobrantes.sum(),
        "fill_rate_pct": (
            100*z.atendidas.sum()/z.D.sum()
        ),
        "capital_parado": z.capital_parado.sum(),
        "costo_pedido": z.costo_pedido.sum()
    }


def group_constraints(frame, alpha, scenario):

    product_floor, category_floor = SCENARIOS[
        scenario
    ]

    constraints = [
        (
            PRODUCTS,
            required_count(alpha, len(frame))
        )
    ]

    if product_floor > 0:

        for p, g in frame.groupby("producto"):

            constraints.append((
                [p],
                required_count(
                    product_floor,
                    len(g)
                )
            ))

    if category_floor > 0:

        for cat, g in frame.groupby("categoria"):

            constraints.append((
                CATEGORY_GROUPS[cat],
                required_count(
                    category_floor,
                    len(g)
                )
            ))

    return constraints


def is_feasible(z, constraints):

    for members, required in constraints:

        covered = z.loc[
            z.producto.isin(members),
            "cubierto"
        ].sum()

        if covered < required:
            return False

    return True


# =====================================================
# 4. FACTOR GLOBAL COMPARABLE
# =====================================================

def common_factor(frame, model, constraints):

    candidates = [K_MIN]

    for members, required in constraints:

        z = frame.loc[
            frame.producto.isin(members)
        ]

        k = exact_k(
            z.D.to_numpy(),
            z[model].to_numpy(),
            required
        )

        candidates.append(k)

    k = max(candidates)

    if k > K_MAX:

        at_cap = evaluate(
            frame,
            model,
            {p: K_MAX for p in PRODUCTS}
        )

        if is_feasible(at_cap, constraints):
            return K_MAX

        return None

    return k


# =====================================================
# 5. CONSTRUCCION DE OPCIONES POR PRODUCTO
# =====================================================

def make_options(frame, model, common):

    rows = []

    for product in PRODUCTS:

        z = frame.loc[
            frame.producto.eq(product)
        ]

        D = z.D.to_numpy()
        F = z[model].to_numpy()
        C = z.costo_unitario.to_numpy()

        if len(z) < MIN_PRODUCT_HISTORY:

            # Evita factores extremos con poco historial.
            # Utiliza el factor global comparable.

            grid = np.array([common])

        else:

            # Incluir el factor global garantiza que
            # el comparador pertenece al espacio factible.

            grid = np.unique(
                np.r_[K_GRID, common]
            )

        for k in grid:

            Q = k * F

            rows.append({
                "producto": product,
                "k": k,
                "cubiertos": int(np.sum(Q >= D)),
                "capital": (
                    np.maximum(Q-D, 0)*C
                ).sum(),
                "n_calibracion": len(z)
            })

    options = pd.DataFrame(rows)

    # Para igual numero de casos cubiertos,
    # conservar la opcion de menor capital.

    options = options.sort_values(
        [
            "producto",
            "cubiertos",
            "capital",
            "k"
        ]
    ).drop_duplicates(
        ["producto", "cubiertos"]
    ).reset_index(drop=True)

    return options


# =====================================================
# 6. PROGRAMACION LINEAL ENTERA
# =====================================================

def solve_milp(options, products, groups):

    rows = [
        options.producto.eq(p).to_numpy(float)
        for p in products
    ]

    lower = [1.0] * len(products)
    upper = [1.0] * len(products)

    coverage = options.cubiertos.to_numpy(
        dtype=float
    )

    for members, required in groups:

        mask = options.producto.isin(
            members
        ).to_numpy(float)

        rows.append(
            mask * coverage
        )

        lower.append(float(required))
        upper.append(np.inf)

    A = csr_matrix(
        np.vstack(rows)
    )

    scale = max(
        1.0,
        options.capital.max()
    )

    start = time.perf_counter()

    result = milp(
        c=options.capital.to_numpy()/scale,
        integrality=np.ones(
            len(options),
            dtype=int
        ),
        bounds=Bounds(
            np.zeros(len(options)),
            np.ones(len(options))
        ),
        constraints=LinearConstraint(
            A,
            np.array(lower),
            np.array(upper)
        ),
        options={
            "time_limit": TIME_LIMIT,
            "mip_rel_gap": MIP_GAP
        }
    )

    elapsed = time.perf_counter() - start

    info = {
        "estado_solver": int(result.status),
        "mensaje_solver": str(result.message),
        "optimalidad_certificada": bool(
            result.status == 0
        ),
        "mip_gap": getattr(
            result,
            "mip_gap",
            np.nan
        ),
        "segundos": elapsed,
        "variables_binarias": len(options),
        "restricciones": len(rows)
    }

    if result.x is None:
        return None, info

    if not np.allclose(
        result.x,
        np.round(result.x),
        atol=1e-5
    ):
        return None, info

    selected = options.loc[
        result.x > 0.5
    ].copy()

    if (
        len(selected) != len(products)
        or selected.producto.nunique() != len(products)
    ):
        return None, info

    for members, required in groups:

        covered = selected.loc[
            selected.producto.isin(members),
            "cubiertos"
        ].sum()

        if covered < required:
            return None, info

    factors = selected.set_index(
        "producto"
    ).k.to_dict()

    return factors, info


# =====================================================
# 7. PRUEBA MATEMATICA DEL SOLVER
# =====================================================

test_options = pd.DataFrame({
    "producto": ["A", "A", "B", "B"],
    "k": [1., 2., 1., 2.],
    "cubiertos": [1, 2, 1, 2],
    "capital": [0., 1., 0., 10.]
})

test_factors, test_info = solve_milp(
    test_options,
    ["A", "B"],
    [(["A", "B"], 3)]
)

assert test_info[
    "optimalidad_certificada"
]

assert test_factors == {
    "A": 2.0,
    "B": 1.0
}

print("PASS - Prueba matematica MILP")


# =====================================================
# 8. ALMACENAMIENTO DE EXPERIMENTOS
# =====================================================

retro_rows = []
temporal_rows = []
product_rows = []
factor_rows = []
solver_rows = []
budget_rows = []


def register(
    model,
    alpha,
    scenario,
    method,
    cut,
    hist,
    evaluation,
    factors,
    constraints,
    source
):

    config = {
        "modelo": model,
        "nivel_calibracion_pct": round(
            100*alpha,
            4
        ),
        "escenario": scenario,
        "metodo": method
    }

    calibrated = evaluate(
        hist,
        model,
        factors
    )

    assert is_feasible(
        calibrated,
        constraints
    )

    observed = evaluate(
        evaluation,
        model,
        factors
    )

    row = {
        **config,
        "corte": cut,
        "fuente": source,
        "n_calibracion": len(hist),
        "servicio_calibracion_pct": (
            100*calibrated.cubierto.mean()
        ),
        "k_min": min(factors.values()),
        "k_max": max(factors.values()),
        **metrics(observed)
    }

    if cut == FINAL_CUT:

        # Comparacion retrospectiva con el factor
        # global necesario para cubrir al menos
        # el mismo numero de observaciones.

        k_equal = exact_k(
            observed.D.to_numpy(),
            observed.F.to_numpy(),
            int(observed.cubierto.sum())
        )

        equal = evaluate(
            evaluation,
            model,
            {p: k_equal for p in PRODUCTS}
        )

        equal_metrics = metrics(equal)

        row.update({
            "k_global_misma_cobertura": k_equal,
            "servicio_global_comparable": (
                equal_metrics["servicio_pct"]
            ),
            "capital_global_comparable": (
                equal_metrics["capital_parado"]
            ),
            "ahorro_misma_cobertura": (
                equal_metrics["capital_parado"]
                - row["capital_parado"]
            ),
            "global_comparable_dentro_rango": (
                k_equal <= K_MAX
            )
        })

        retro_rows.append(row)

        # Las demandas finales son desconocidas.

        F_final = final[model].to_numpy()

        k_final = final.producto.map(
            factors
        ).to_numpy()

        Q_final = F_final * k_final

        investment = (
            Q_final
            * final.costo_unitario.to_numpy()
        ).sum()

        budget_rows.append({
            **config,
            "n": len(final),
            "inversion_candidata": investment,
            "unidades_pedidas": Q_final.sum(),
            "k_min": min(factors.values()),
            "k_max": max(factors.values())
        })

    else:

        temporal_rows.append(row)

    # Diagnostico por producto.

    for p, g in observed.groupby("producto"):

        product_rows.append({
            **config,
            "corte": cut,
            "producto": p,
            "categoria": CATEGORY_MAP[p],
            **metrics(g)
        })

    # Registrar los 17 factores.

    counts = hist.groupby(
        "producto"
    ).size().to_dict()

    for p in PRODUCTS:

        factor_rows.append({
            **config,
            "corte": cut,
            "producto": p,
            "categoria": CATEGORY_MAP[p],
            "k": factors[p],
            "n_calibracion": counts.get(p, 0),
            "historial_escaso": (
                counts.get(p, 0)
                < MIN_PRODUCT_HISTORY
            ),
            "fuente": source
        })


# =====================================================
# 9. EXPERIMENTOS DE OPTIMIZACION
# =====================================================

section("OPTIMIZACION POR PRODUCTO")

for model in MODELS:

    section(f"MODELO: {model}")

    for cut in CUTS + [FINAL_CUT]:

        hist = data.loc[
            data.corte.lt(cut)
            & data.objetivo.le(cut)
        ].copy()

        assert len(hist) > 0
        assert hist.corte.lt(cut).all()
        assert hist.objetivo.le(cut).all()

        if cut == FINAL_CUT:

            assert len(hist) == 8232

            # Evaluacion retrospectiva,
            # separada del walk-forward.

            evaluation = hist.copy()

        else:

            evaluation = data.loc[
                data.corte.eq(cut)
            ].copy()

        print(
            f"\nCORTE {cut} | "
            f"Calibracion={len(hist):,} | "
            f"Evaluacion={len(evaluation):,}",
            flush=True
        )

        for alpha in ALPHAS:

            for scenario in SCENARIOS:

                constraints = group_constraints(
                    hist,
                    alpha,
                    scenario
                )

                common = common_factor(
                    hist,
                    model,
                    constraints
                )

                solver_config = {
                    "modelo": model,
                    "corte": cut,
                    "nivel_calibracion_pct": round(
                        100*alpha,
                        4
                    ),
                    "escenario": scenario
                }

                if common is None:

                    solver_rows.append({
                        **solver_config,
                        "estado_solver": 2,
                        "mensaje_solver": (
                            "No factible dentro de k <= 3"
                        ),
                        "optimalidad_certificada": False,
                        "solucion_utilizada": False
                    })

                    continue

                global_factors = {
                    p: common
                    for p in PRODUCTS
                }

                register(
                    model,
                    alpha,
                    scenario,
                    "global",
                    cut,
                    hist,
                    evaluation,
                    global_factors,
                    constraints,
                    "cuantil_global"
                )

                options = make_options(
                    hist,
                    model,
                    common
                )

                factors, info = solve_milp(
                    options,
                    PRODUCTS,
                    constraints
                )

                source = "MILP"

                if factors is not None:

                    check = evaluate(
                        hist,
                        model,
                        factors
                    )

                    baseline = evaluate(
                        hist,
                        model,
                        global_factors
                    )

                    valid = is_feasible(
                        check,
                        constraints
                    )

                    better = (
                        check.capital_parado.sum()
                        <= baseline.capital_parado.sum()
                        + 1e-5
                    )

                    if not valid or not better:
                        factors = None

                if factors is None:

                    # Respaldo operativo.
                    # No se presenta como optimo MILP.

                    factors = global_factors.copy()
                    source = "respaldo_global"

                solver_rows.append({
                    **solver_config,
                    **info,
                    "solucion_utilizada": (
                        source == "MILP"
                    ),
                    "fuente_final": source
                })

                register(
                    model,
                    alpha,
                    scenario,
                    "diferenciado_MILP",
                    cut,
                    hist,
                    evaluation,
                    factors,
                    constraints,
                    source
                )

                print(
                    f"  {100*alpha:.2f}% | "
                    f"{scenario} | "
                    f"Solver={info['estado_solver']} | "
                    f"{source}",
                    flush=True
                )

            # Comparador sencillo adicional:
            # cuantil independiente por producto.

            constraints = group_constraints(
                hist,
                alpha,
                "sin_piso"
            )

            common = common_factor(
                hist,
                model,
                constraints
            )

            if common is not None:

                factors = {}

                for p in PRODUCTS:

                    z = hist.loc[
                        hist.producto.eq(p)
                    ]

                    if len(z) == 0:

                        factors[p] = common
                        continue

                    kp = exact_k(
                        z.D.to_numpy(),
                        z[model].to_numpy(),
                        required_count(
                            alpha,
                            len(z)
                        )
                    )

                    if len(z) < MIN_PRODUCT_HISTORY:
                        kp = max(kp, common)

                    factors[p] = min(
                        kp,
                        K_MAX
                    )

                check = evaluate(
                    hist,
                    model,
                    factors
                )

                if is_feasible(
                    check,
                    constraints
                ):

                    register(
                        model,
                        alpha,
                        "sin_piso",
                        "cuantil_producto",
                        cut,
                        hist,
                        evaluation,
                        factors,
                        constraints,
                        "cuantil_independiente"
                    )


# =====================================================
# 10. CONSOLIDACION DE RESULTADOS
# =====================================================

retro = pd.DataFrame(retro_rows)
temporal = pd.DataFrame(temporal_rows)
products = pd.DataFrame(product_rows)
factors = pd.DataFrame(factor_rows)
solver = pd.DataFrame(solver_rows)
budget = pd.DataFrame(budget_rows)

assert not temporal.duplicated(
    GROUP + ["corte"]
).any()

assert not factors.duplicated(
    GROUP + ["corte", "producto"]
).any()

assert factors.k.between(
    K_MIN,
    K_MAX
).all()

summary = temporal.groupby(
    GROUP
).agg(
    n=("n", "sum"),
    n_cortes=("corte", "nunique"),
    cubiertos=("cubiertos", "sum"),
    peor_corte_pct=("servicio_pct", "min"),
    demanda=("demanda", "sum"),
    unidades_atendidas=("unidades_atendidas", "sum"),
    unidades_faltantes=("unidades_faltantes", "sum"),
    capital_parado=("capital_parado", "sum"),
    costo_pedido=("costo_pedido", "sum"),
    k_min=("k_min", "min"),
    k_max=("k_max", "max")
).reset_index()

summary["servicio_pct"] = (
    100*summary.cubiertos/summary.n
)

summary["fill_rate_pct"] = (
    100*summary.unidades_atendidas
    / summary.demanda
)

summary["evaluacion_completa"] = (
    summary.n.eq(6580)
    & summary.n_cortes.eq(4)
)

# No comparar politicas evaluadas en menos cortes.

complete = summary.loc[
    summary.evaluacion_completa
].copy()

assert complete.n.eq(6580).all()


# =====================================================
# 11. RIESGO POR PRODUCTO Y CATEGORIA
# =====================================================

p_temporal = products.loc[
    products.corte.ne(FINAL_CUT)
].copy()

p_summary = p_temporal.groupby(
    GROUP + ["producto", "categoria"]
).agg(
    n=("n", "sum"),
    cubiertos=("cubiertos", "sum"),
    capital_parado=("capital_parado", "sum"),
    unidades_faltantes=("unidades_faltantes", "sum")
).reset_index()

p_summary["servicio_pct"] = (
    100*p_summary.cubiertos/p_summary.n
)

worst_product = p_summary.groupby(
    GROUP
).agg(
    peor_producto_pct=("servicio_pct", "min"),
    productos_evaluados=("producto", "nunique")
).reset_index()

c_summary = p_summary.groupby(
    GROUP + ["categoria"]
).agg(
    n=("n", "sum"),
    cubiertos=("cubiertos", "sum"),
    capital_parado=("capital_parado", "sum")
).reset_index()

c_summary["servicio_pct"] = (
    100*c_summary.cubiertos/c_summary.n
)

worst_category = c_summary.groupby(
    GROUP
).agg(
    peor_categoria_pct=("servicio_pct", "min"),
    categorias_evaluadas=("categoria", "nunique")
).reset_index()

complete = complete.merge(
    worst_product,
    on=GROUP,
    validate="one_to_one"
).merge(
    worst_category,
    on=GROUP,
    validate="one_to_one"
)

complete = complete.sort_values(
    "capital_parado"
)


# =====================================================
# 12. CONTROL DE REPRODUCIBILIDAD
# =====================================================

section("CONTROL DE REPRODUCIBILIDAD")

reference = complete.loc[
    complete.metodo.eq("global")
    & complete.escenario.eq("sin_piso")
]

comparison = reference.merge(
    previous_global,
    on=[
        "modelo",
        "nivel_calibracion_pct"
    ],
    suffixes=("_10", "_09"),
    validate="one_to_one"
)

assert len(comparison) > 0

assert np.allclose(
    comparison.servicio_pct_10,
    comparison.servicio_pct_09,
    atol=1e-8,
    rtol=0
)

assert np.allclose(
    comparison.capital_parado_10,
    comparison.capital_parado_09,
    atol=0.01,
    rtol=0
)

print("PASS - Politicas globales reproducidas")
print("Comparaciones verificadas:", len(comparison))


# =====================================================
# 13. RESULTADOS RETROSPECTIVOS
# =====================================================

section("OPTIMOS RETROSPECTIVOS")

cols_retro = GROUP + [
    "servicio_pct",
    "capital_parado",
    "ahorro_misma_cobertura",
    "k_min",
    "k_max"
]

print(
    retro.loc[
        retro.nivel_calibracion_pct.eq(90)
        & retro.metodo.eq("diferenciado_MILP")
    ][cols_retro]
    .sort_values("capital_parado")
    .round(4)
    .to_string(index=False)
)


# =====================================================
# 14. COMPARACIONES TEMPORALES PAREADAS
# =====================================================

MATCH = [
    "modelo",
    "nivel_calibracion_pct",
    "escenario"
]

baseline = complete.loc[
    complete.metodo.eq("global")
].drop(columns="metodo")

different = complete.loc[
    complete.metodo.eq("diferenciado_MILP")
].drop(columns="metodo")

paired = different.merge(
    baseline,
    on=MATCH,
    suffixes=("_milp", "_global"),
    validate="one_to_one"
)

paired["ahorro_USD"] = (
    paired.capital_parado_global
    - paired.capital_parado_milp
)

paired["ahorro_pct"] = (
    100*paired.ahorro_USD
    / paired.capital_parado_global
)

paired["delta_servicio_pp"] = (
    paired.servicio_pct_milp
    - paired.servicio_pct_global
)

paired["delta_peor_producto_pp"] = (
    paired.peor_producto_pct_milp
    - paired.peor_producto_pct_global
)

paired["delta_peor_corte_pp"] = (
    paired.peor_corte_pct_milp
    - paired.peor_corte_pct_global
)

paired["domina_global"] = (
    paired.ahorro_USD.ge(0)
    & paired.delta_servicio_pp.ge(0)
    & paired.delta_peor_producto_pp.ge(0)
    & paired.delta_peor_corte_pp.ge(0)
    & (
        paired.ahorro_USD.gt(1e-8)
        | paired.delta_servicio_pp.gt(1e-8)
        | paired.delta_peor_producto_pp.gt(1e-8)
        | paired.delta_peor_corte_pp.gt(1e-8)
    )
)

section("COMPARACION TEMPORAL MILP VS GLOBAL")

print(
    paired.sort_values(
        "ahorro_USD",
        ascending=False
    )[
        MATCH + [
            "ahorro_USD",
            "ahorro_pct",
            "delta_servicio_pp",
            "delta_peor_producto_pp",
            "delta_peor_corte_pp",
            "domina_global"
        ]
    ].head(20)
    .round(4)
    .to_string(index=False)
)


# =====================================================
# 15. SELECCION MULTICRITERIO
# =====================================================

section("MEJORES POLITICAS TEMPORALES")

criteria = [
    ("global_90", 90, 0, 0, 0),
    ("global_92", 92, 0, 0, 0),
    ("global_95", 95, 0, 0, 0),
    ("peor_corte_90", 90, 90, 0, 0),
    ("peor_corte_91", 90, 91, 0, 0),
    ("peor_corte_92", 90, 92, 0, 0),
    ("producto_85", 90, 0, 85, 0),
    ("producto_90", 90, 0, 90, 0),
    ("categoria_90", 90, 0, 0, 90),
    ("robusta_producto_85", 90, 90, 85, 0),
    ("robusta_producto_90", 90, 90, 90, 0)
]

selection_rows = []

for name, service, worst, product, category in criteria:

    for family in ["global", "diferenciado"]:

        if family == "global":

            candidates = complete.loc[
                complete.metodo.eq("global")
            ]

        else:

            candidates = complete.loc[
                complete.metodo.ne("global")
            ]

        feasible = candidates.loc[
            candidates.servicio_pct.ge(service)
            & candidates.peor_corte_pct.ge(worst)
            & candidates.peor_producto_pct.ge(product)
            & candidates.peor_categoria_pct.ge(category)
            & candidates.productos_evaluados.eq(17)
            & candidates.categorias_evaluadas.eq(8)
        ]

        if feasible.empty:

            print(
                f"{name} | {family} | NO FACTIBLE"
            )

            continue

        best = feasible.sort_values(
            "capital_parado"
        ).iloc[0].to_dict()

        selection_rows.append({
            "restriccion": name,
            "familia": family,
            **best
        })

selection = pd.DataFrame(selection_rows)

display_cols = [
    "restriccion",
    "familia",
    "modelo",
    "metodo",
    "escenario",
    "nivel_calibracion_pct",
    "servicio_pct",
    "peor_corte_pct",
    "peor_producto_pct",
    "capital_parado"
]

print(
    selection[display_cols]
    .round(4)
    .to_string(index=False)
)


# =====================================================
# 16. FRONTERA MULTIOBJETIVO
# =====================================================

section("FRONTERA DE PARETO")

values = complete[
    [
        "capital_parado",
        "servicio_pct",
        "peor_corte_pct",
        "peor_producto_pct"
    ]
].to_numpy(copy=True)

values[:, 1:] *= -1

nondominated = np.ones(
    len(values),
    dtype=bool
)

for i in range(len(values)):

    dominance = (
        np.all(values <= values[i], axis=1)
        & np.any(values < values[i], axis=1)
    )

    nondominated[i] = not dominance.any()

pareto = complete.loc[
    nondominated
].copy()

print("Politicas no dominadas:", len(pareto))


# =====================================================
# 17. PRESUPUESTOS Y FACTORES FINALES
# =====================================================

section("PRESUPUESTOS FINALES CANDIDATOS")

selected_budget = selection.merge(
    budget,
    on=GROUP,
    how="left",
    suffixes=("_historico", "_final"),
    validate="many_to_one"
)

selected_budget["disponible_final"] = (
    selected_budget.inversion_candidata.notna()
)

print(
    selected_budget[
        [
            "restriccion",
            "familia",
            "modelo",
            "metodo",
            "escenario",
            "servicio_pct",
            "peor_corte_pct",
            "peor_producto_pct",
            "inversion_candidata",
            "disponible_final"
        ]
    ].round(4).to_string(index=False)
)

final_factors = factors.loc[
    factors.corte.eq(FINAL_CUT)
].copy()

candidate_frames = []

for _, row in selection.iterrows():

    mask = np.ones(
        len(final_factors),
        dtype=bool
    )

    for col in GROUP:

        mask &= final_factors[col].eq(
            row[col]
        ).to_numpy()

    f = final_factors.loc[mask]

    if len(f) != 17:
        continue

    kp = f.set_index(
        "producto"
    ).k.to_dict()

    z = final[
        ID + [
            "objetivo",
            "categoria",
            "costo_unitario"
        ]
    ].copy()

    z["restriccion"] = row.restriccion
    z["familia"] = row.familia

    for col in GROUP:
        z[col] = row[col]

    z["F"] = final[
        row.modelo
    ].to_numpy()

    z["k"] = z.producto.map(kp)

    z["Q_candidato"] = z.k * z.F

    z["inversion_candidata"] = (
        z.Q_candidato
        * z.costo_unitario
    )

    assert len(z) == 1700
    assert not z.duplicated(KEY).any()
    assert np.isfinite(z.Q_candidato).all()

    candidate_frames.append(z)

candidates = (
    pd.concat(candidate_frames, ignore_index=True)
    if candidate_frames
    else pd.DataFrame()
)


# =====================================================
# 18. AUDITORIA DEL OPTIMIZADOR
# =====================================================

section("AUDITORIA DE PROGRAMACION ENTERA")

print(
    solver.estado_solver.value_counts()
    .sort_index()
    .to_string()
)

print(
    "Optimos certificados:",
    solver.optimalidad_certificada.sum()
)

print(
    "Soluciones MILP utilizadas:",
    solver.solucion_utilizada.sum()
)

print(
    "Politicas que dominan al factor global:",
    paired.domina_global.sum()
)

print(
    "Evaluaciones temporales completas:",
    len(complete)
)

print(
    "Evaluaciones temporales incompletas:",
    (~summary.evaluacion_completa).sum()
)


# =====================================================
# 19. EXPORTACION DE TABLAS
# =====================================================

tables = {
    "10_optimos_retrospectivos": retro,
    "10_evaluacion_temporal": temporal,
    "10_resumen_completo": summary,
    "10_resumen_temporal": complete,
    "10_riesgo_producto": p_summary,
    "10_riesgo_categoria": c_summary,
    "10_factores_por_corte": factors,
    "10_factores_finales": final_factors,
    "10_comparacion_pareada": paired,
    "10_politicas_seleccionadas": selection,
    "10_frontera_pareto": pareto,
    "10_presupuestos_finales": budget,
    "10_presupuestos_seleccionados": selected_budget,
    "10_pedidos_candidatos": candidates,
    "10_auditoria_solver": solver
}

for name, table in tables.items():

    table.to_csv(
        OUT / f"{name}.csv",
        index=False
    )

    print(f"Guardado: {name}.csv")


# =====================================================
# 20. VISUALIZACIONES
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


# 20.1. Frontera economica temporal.

plt.figure(figsize=(11, 7))

for method, g in complete.groupby("metodo"):

    plt.scatter(
        g.servicio_pct,
        g.capital_parado,
        s=24,
        alpha=0.6,
        label=method
    )

plt.axvline(
    90,
    color=GOLD,
    linestyle="--"
)

plt.xlabel("Servicio temporal acumulado (%)")
plt.ylabel("Capital parado acumulado (USD)")
plt.title("Optimizacion global frente a diferenciada")
plt.ticklabel_format(style="plain", axis="y")
plt.legend()

savefig("10_frontera_economica.png")


# 20.2. Frontera de Pareto.

plt.figure(figsize=(11, 7))

plt.scatter(
    complete.servicio_pct,
    complete.capital_parado,
    c=complete.peor_producto_pct,
    cmap="viridis",
    s=25,
    alpha=0.45
)

plt.colorbar(
    label="Servicio del peor producto (%)"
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

plt.xlabel("Servicio global (%)")
plt.ylabel("Capital parado acumulado (USD)")
plt.title("Pareto: capital, servicio y proteccion")
plt.ticklabel_format(style="plain", axis="y")
plt.legend()

savefig("10_frontera_pareto.png")


# 20.3. Ahorro y diferencia de servicio.

plt.figure(figsize=(11, 7))

for scenario, g in paired.groupby("escenario"):

    plt.scatter(
        g.delta_servicio_pp,
        g.ahorro_USD,
        label=scenario,
        alpha=0.65
    )

plt.axhline(0, color=BLUE, linestyle="--")
plt.axvline(0, color=BLUE, linestyle="--")

plt.xlabel("Diferencia de servicio MILP - global (pp)")
plt.ylabel("Ahorro frente al factor global (USD)")
plt.title("Complementariedad economica y servicio")
plt.ticklabel_format(style="plain", axis="y")
plt.legend()

savefig("10_ahorro_vs_servicio.png")


# 20.4. Comparacion de factores y proteccion.

example = selection.loc[
    selection.restriccion.eq("peor_corte_90")
    & selection.familia.eq("diferenciado")
]

if not example.empty:

    best = example.iloc[0]

    mask = np.ones(
        len(final_factors),
        dtype=bool
    )

    for col in GROUP:

        mask &= final_factors[col].eq(
            best[col]
        ).to_numpy()

    z = final_factors.loc[mask].sort_values(
        "producto"
    )

    if len(z) == 17:

        plt.figure(figsize=(11, 6))

        plt.bar(
            z.producto,
            z.k,
            color=BLUE
        )

        plt.axhline(
            1,
            color=GOLD,
            linestyle="--"
        )

        plt.xlabel("Producto")
        plt.ylabel("Factor de reposicion")
        plt.title("Factores diferenciados candidatos")

        savefig("10_factores_diferenciados.png")

    mask = np.ones(
        len(p_summary),
        dtype=bool
    )

    for col in GROUP:

        mask &= p_summary[col].eq(
            best[col]
        ).to_numpy()

    z = p_summary.loc[mask].sort_values(
        "servicio_pct"
    )

    plt.figure(figsize=(10, 7))

    plt.barh(
        z.producto,
        z.servicio_pct,
        color=[
            GREEN if x >= 90 else GOLD
            for x in z.servicio_pct
        ]
    )

    plt.axvline(
        90,
        color=BLUE,
        linestyle="--"
    )

    plt.xlabel("Servicio temporal obtenido (%)")
    plt.title("Proteccion diferenciada por producto")

    savefig("10_servicio_por_producto.png")


# 20.5. Comparacion de restricciones.

if not selection.empty:

    plot = selection.pivot(
        index="restriccion",
        columns="familia",
        values="capital_parado"
    )

    plot.plot(
        kind="barh",
        figsize=(11, 8)
    )

    plt.xlabel("Capital parado acumulado (USD)")
    plt.ylabel("Restriccion")
    plt.title("Costo de la proteccion farmacaceutica")
    plt.ticklabel_format(style="plain", axis="x")

    savefig("10_comparacion_restricciones.png")


# =====================================================
# 21. RESUMEN FINAL
# =====================================================

section("FASE 10 COMPLETADA")

print("Productos:", len(PRODUCTS))
print("Categorias:", len(CATEGORY_GROUPS))
print("Modelos:", len(MODELS))
print("Escenarios MILP:", len(SCENARIOS))
print("Niveles de calibracion:", len(ALPHAS))
print("Intentos registrados:", len(solver))
print("Politicas completas:", len(complete))
print("Politicas Pareto:", len(pareto))
print("Soluciones retrospectivas:", len(retro))
print("Registros de factores:", len(factors))
print("Series finales:", len(final))
print("Tablas generadas:", len(tables))

print("\nCONTROL METODOLOGICO")
print("1. Optimizacion entera con variables binarias.")
print("2. Un factor seleccionado por producto.")
print("3. Restricciones globales y por grupo.")
print("4. Factores comprendidos entre 0.8 y 3.0.")
print("5. Respaldo global para historial escaso.")
print("6. Calibracion con etiquetas conocidas al corte.")
print("7. Optimos retrospectivos separados.")
print("8. Evaluaciones incompletas excluidas.")
print("9. Auditoria de optimalidad y factibilidad.")
print("10. Comparacion con politicas globales.")
print("11. No se garantiza servicio futuro.")
print("12. No se ha generado el pedido oficial.")

print("\nTablas:", OUT)
print("Figuras:", FIG)
