import os

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from pathlib import Path
import json
import random
import time
import joblib

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch import nn
from torch.nn import functional as TF
from torch.utils.data import DataLoader, TensorDataset

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer


# =====================================================
# 1. CONFIGURACION
# =====================================================

ROOT = Path(__file__).resolve().parents[2]

RAW = ROOT / "data/raw"
PROC = ROOT / "data/processed"
ML = ROOT / "results/tables/machine_learning"
STAT = ROOT / "results/tables/statistical"

OUT = ROOT / "results/tables/deep_learning"
FIG = ROOT / "results/figures/deep_learning"
MODELDIR = ROOT / "models/deep_learning"

for folder in [OUT, FIG, MODELDIR]:
    folder.mkdir(parents=True, exist_ok=True)

SEED = 42
EPOCHS = 24
BATCH = 512
LR = 0.001
WINDOW = 12

torch.set_num_threads(4)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.use_deterministic_algorithms(
    True,
    warn_only=True
)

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

EXPERIMENTS = [
    ("mlp", "directo"),
    ("mlp", "multiplicativo"),
    ("lstm", "multiplicativo"),
    ("gru", "multiplicativo"),
    ("tcn", "multiplicativo")
]

MODELS = [
    f"{a}_{b}"
    for a, b in EXPERIMENTS
]

def section(title):
    print("\n" + "=" * 90)
    print(title)
    print("=" * 90)

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


section("PHARMACY INTELLIGENCE LAB")
print("FASE 6 - DEEP LEARNING INTELLIGENCE")
print("PyTorch:", torch.__version__)
print("Dispositivo:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Epocas:", EPOCHS)
print("Batch:", BATCH)
print("Semilla:", SEED)


# =====================================================
# 2. CARGA Y CONTROL DE DATOS
# =====================================================

features = pd.read_csv(PROC / "03_features.csv")
labels = pd.read_csv(PROC / "03_labels.csv")
official = pd.read_csv(PROC / "03_validacion_oficial.csv")
final_keys = pd.read_csv(PROC / "03_prediccion_final.csv")

raw = pd.read_csv(RAW / "ventas_mensuales.csv")
cost = pd.read_csv(RAW / "costos_productos.csv")

previous = pd.read_csv(
    ML / "05_predicciones_consolidadas.csv"
)

manifest = json.loads(
    (PROC / "03_manifest.json").read_text(
        encoding="utf-8-sig"
    )
)

CAT = manifest["categorical"]

NUM = [
    c for c in manifest["numeric"]
    if c != "base"
] + ["anchor_exp"]

PREDICTORS = CAT + NUM

FORBIDDEN = {
    "D",
    "objetivo",
    "corte",
    "h_real",
    "residuo",
    "ratio_objetivo"
}

assert not set(PREDICTORS) & FORBIDDEN
assert not features.duplicated(ID).any()
assert not labels.duplicated(KEY+["objetivo"]).any()

raw["periodo"] = pd.PeriodIndex(
    raw.periodo,
    freq="M"
)


# =====================================================
# 3. REFERENCIA EXPONENCIAL CAUSAL
# =====================================================

anchors = []

for cut in sorted(features.corte.unique()):

    t = pd.Period(cut, freq="M")

    hist = raw.loc[
        raw.periodo <= t
    ].copy()

    ages = t.ordinal - hist.periodo.astype("int64")

    assert (ages >= 0).all()

    hist["w"] = 2.0**(-ages/3.0)
    hist["wy"] = hist.w*hist.cantidad

    a = hist.groupby(KEY).agg(
        numerator=("wy", "sum"),
        denominator=("w", "sum")
    ).reset_index()

    a["anchor_exp"] = (
        a.numerator/a.denominator
    )

    a["corte"] = cut

    anchors.append(
        a[KEY+["corte", "anchor_exp"]]
    )

anchors = pd.concat(
    anchors,
    ignore_index=True
)

features = features.merge(
    anchors,
    on=KEY+["corte"],
    validate="many_to_one"
)

assert len(features) == 61550
assert (features.anchor_exp > 0).all()

reference = pd.read_csv(
    STAT / "04_predicciones_multihorizonte.csv"
)

check = features[
    ID+["anchor_exp"]
].merge(
    reference[ID+["media_exponencial"]],
    on=ID,
    validate="one_to_one"
)

assert len(check) == len(reference)

assert np.allclose(
    check.anchor_exp,
    check.media_exponencial,
    rtol=1e-9,
    atol=1e-9
)

print("\nPASS - Referencia exponencial reproducida")

train = features.merge(
    labels[KEY+["objetivo", "D"]],
    on=KEY+["objetivo"],
    how="inner",
    validate="many_to_one"
)

train = train.loc[train.D.notna()].copy()

assert len(train) == 55359
assert (train.D > 0).all()

print("Dataset supervisado:", train.shape)


# =====================================================
# 4. CONSTRUCCION DE SECUENCIAS
# =====================================================

# Orden cronologico: del mes mas antiguo al mas reciente.

LAGS = [
    f"lag_{j}"
    for j in range(WINDOW-1, -1, -1)
]

def make_sequences(df):

    values = df[LAGS].to_numpy(
        dtype=np.float32
    )

    observed = np.isfinite(values)

    anchor = df.anchor_exp.to_numpy(
        dtype=np.float32
    )[:, None]

    # Normalizacion respecto al nivel individual.
    relative = values/anchor

    # Los faltantes se codifican con un valor auxiliar
    # y una mascara independiente de observacion.
    # No se interpretan como demanda real cero.

    relative = np.where(
        observed,
        relative,
        0.0
    )

    relative = np.log1p(relative)

    seq = np.stack(
        [
            relative,
            observed.astype(np.float32)
        ],
        axis=-1
    )

    assert np.isfinite(seq).all()

    return seq.astype(np.float32)


# =====================================================
# 5. PREPROCESAMIENTO POR CORTE
# =====================================================

def make_preprocessor():

    return ColumnTransformer(
        [
            (
                "numeric",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median",
                            keep_empty_features=True
                        )
                    ),
                    ("scaler", StandardScaler())
                ]),
                NUM
            ),
            (
                "categorical",
                Pipeline([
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
                ]),
                CAT
            )
        ],
        remainder="drop"
    )


# =====================================================
# 6. ARQUITECTURAS NEURONALES
# =====================================================

class CausalConv(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        dilation
    ):
        super().__init__()

        kernel = 3

        self.padding = (
            kernel-1
        )*dilation

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel,
            dilation=dilation
        )

    def forward(self, x):

        x = TF.pad(
            x,
            (self.padding, 0)
        )

        return self.conv(x)


class DemandNetwork(nn.Module):

    def __init__(self, n_features, architecture):
        super().__init__()

        self.architecture = architecture

        self.context = nn.Sequential(
            nn.Linear(n_features, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(96, 48),
            nn.GELU()
        )

        if architecture == "lstm":

            self.sequence = nn.LSTM(
                input_size=2,
                hidden_size=32,
                batch_first=True
            )

            seq_size = 32

        elif architecture == "gru":

            self.sequence = nn.GRU(
                input_size=2,
                hidden_size=32,
                batch_first=True
            )

            seq_size = 32

        elif architecture == "tcn":

            self.sequence = nn.Sequential(
                CausalConv(2, 32, 1),
                nn.GELU(),
                CausalConv(32, 32, 2),
                nn.GELU(),
                CausalConv(32, 32, 4),
                nn.GELU()
            )

            seq_size = 32

        elif architecture == "mlp":

            self.sequence = None

            seq_size = 0

        else:
            raise ValueError(architecture)

        self.head = nn.Sequential(
            nn.Linear(48+seq_size, 48),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(48, 16),
            nn.GELU(),
            nn.Linear(16, 1)
        )

        # Softplus(0.5413) es aproximadamente 1.
        nn.init.constant_(
            self.head[-1].bias,
            0.5413
        )

    def forward(self, x, seq):

        context = self.context(x)

        if self.architecture in ["lstm", "gru"]:

            output, _ = self.sequence(seq)

            temporal = output[:, -1, :]

            context = torch.cat(
                [context, temporal],
                dim=1
            )

        elif self.architecture == "tcn":

            output = self.sequence(
                seq.transpose(1, 2)
            )

            temporal = output[:, :, -1]

            context = torch.cat(
                [context, temporal],
                dim=1
            )

        z = self.head(context).squeeze(-1)

        return TF.softplus(z)+1e-6


# =====================================================
# 7. ENTRENAMIENTO
# =====================================================

def tensor(a):
    return torch.as_tensor(
        a,
        dtype=torch.float32
    )


def fit_network(
    architecture,
    mode,
    X_train,
    S_train,
    y_train,
    B_train,
    X_pred,
    S_pred,
    B_pred,
    cut
):

    seed_all(SEED)

    model = DemandNetwork(
        X_train.shape[1],
        architecture
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR,
        weight_decay=1e-4
    )

    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=EPOCHS
        )
    )

    scale = float(np.mean(y_train))

    assert scale > 0

    dataset = TensorDataset(
        tensor(X_train),
        tensor(S_train),
        tensor(y_train),
        tensor(B_train)
    )

    generator = torch.Generator()
    generator.manual_seed(SEED)

    loader = DataLoader(
        dataset,
        batch_size=BATCH,
        shuffle=True,
        generator=generator,
        num_workers=0
    )

    history = []

    for epoch in range(1, EPOCHS+1):

        model.train()

        total_abs_error = 0.0
        total_demand = 0.0

        for x, s, d, b in loader:

            x = x.to(DEVICE)
            s = s.to(DEVICE)
            d = d.to(DEVICE)
            b = b.to(DEVICE)

            optimizer.zero_grad(
                set_to_none=True
            )

            output = model(x, s)

            if mode == "directo":
                prediction = output*scale
            else:
                prediction = output*b

            error = torch.abs(
                prediction-d
            )

            loss = error.mean()/scale

            assert torch.isfinite(loss)

            loss.backward()

            nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=5.0
            )

            optimizer.step()

            total_abs_error += error.detach().sum().item()
            total_demand += d.sum().item()

        scheduler.step()

        train_wape = (
            100*total_abs_error/total_demand
        )

        history.append({
            "corte": cut,
            "modelo": f"{architecture}_{mode}",
            "epoca": epoch,
            "WAPE_train_online_pct": train_wape,
            "learning_rate": (
                optimizer.param_groups[0]["lr"]
            )
        })

        if epoch in [1, 6, 12, 18, EPOCHS]:

            print(
                f"  Epoch {epoch:02d}/{EPOCHS} | "
                f"Train WAPE online: {train_wape:.4f}%",
                flush=True
            )

    # El WAPE online resume predicciones hechas durante
    # las actualizaciones, no una evaluacion independiente.

    model.eval()

    forecasts = []

    with torch.inference_mode():

        for start in range(
            0,
            len(X_pred),
            BATCH
        ):

            stop = start+BATCH

            x = tensor(
                X_pred[start:stop]
            ).to(DEVICE)

            s = tensor(
                S_pred[start:stop]
            ).to(DEVICE)

            output = model(x, s).cpu().numpy()

            if mode == "directo":
                pred = output*scale
            else:
                pred = output*B_pred[start:stop]

            forecasts.append(pred)

    forecast = np.concatenate(
        forecasts
    ).astype(float)

    assert np.isfinite(forecast).all()
    assert (forecast > 0).all()

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    if cut == FINAL_CUT:

        torch.save(
            {
                "state_dict": model.cpu().state_dict(),
                "architecture": architecture,
                "mode": mode,
                "n_features": X_train.shape[1],
                "scale": scale,
                "window": WINDOW,
                "seed": SEED
            },
            MODELDIR / f"{architecture}_{mode}.pt"
        )

    return forecast, history, parameters


# =====================================================
# 8. WALK-FORWARD MULTIHORIZONTE
# =====================================================

section("ENTRENAMIENTO TEMPORAL")

frames = []
history_rows = []
timings = []

for cut in CUTS+[FINAL_CUT]:

    section(f"CORTE {cut}")

    fit = train.loc[
        train.objetivo.le(cut)
    ].copy()

    predict = features.loc[
        features.corte.eq(cut)
    ].copy()

    assert fit.objetivo.le(cut).all()
    assert fit.corte.lt(cut).all()
    assert predict.corte.eq(cut).all()

    preprocessor = make_preprocessor()

    X_train = preprocessor.fit_transform(
        fit[PREDICTORS]
    ).astype(np.float32)

    X_pred = preprocessor.transform(
        predict[PREDICTORS]
    ).astype(np.float32)

    S_train = make_sequences(fit)
    S_pred = make_sequences(predict)

    y_train = fit.D.to_numpy(
        dtype=np.float32
    )

    B_train = fit.anchor_exp.to_numpy(
        dtype=np.float32
    )

    B_pred = predict.anchor_exp.to_numpy(
        dtype=np.float32
    )

    assert np.isfinite(X_train).all()
    assert np.isfinite(X_pred).all()

    print("Train contexto:", X_train.shape)
    print("Train secuencias:", S_train.shape)
    print("Prediccion contexto:", X_pred.shape)
    print("Ultima etiqueta:", fit.objetivo.max())

    result = predict[
        ID+["objetivo", "h_real"]
    ].copy()

    for architecture, mode in EXPERIMENTS:

        name = f"{architecture}_{mode}"

        print(f"\nMODELO: {name}", flush=True)

        start = time.perf_counter()

        F, history, n_params = fit_network(
            architecture,
            mode,
            X_train,
            S_train,
            y_train,
            B_train,
            X_pred,
            S_pred,
            B_pred,
            cut
        )

        result[name] = F

        history_rows.extend(history)

        elapsed = time.perf_counter()-start

        timings.append({
            "corte": cut,
            "modelo": name,
            "parametros": n_params,
            "n_train": len(fit),
            "n_predict": len(predict),
            "segundos": elapsed,
            "dispositivo": str(DEVICE)
        })

        print(
            f"OK | {name} | "
            f"Parametros={n_params:,} | "
            f"Tiempo={elapsed:.2f}s | "
            f"Media={F.mean():.4f}",
            flush=True
        )

    frames.append(result)

    result.to_csv(
        OUT / f"06_checkpoint_{cut}.csv",
        index=False
    )

    pd.DataFrame(history_rows).to_csv(
        OUT / "06_historial_entrenamiento.csv",
        index=False
    )

    pd.DataFrame(timings).to_csv(
        OUT / "06_tiempos.csv",
        index=False
    )

    if cut == FINAL_CUT:

        joblib.dump(
            preprocessor,
            MODELDIR / "preprocesador.joblib"
        )

wide = pd.concat(
    frames,
    ignore_index=True
)

assert not wide.duplicated(ID).any()


# =====================================================
# 9. VALIDACION OFICIAL
# =====================================================

section("VALIDACION OFICIAL")

validation = official[
    ID+["objetivo", "D"]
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

combined = pd.concat(
    [previous, long],
    ignore_index=True
)

assert not combined.duplicated(
    ID+["modelo"]
).any()

assert combined.modelo.nunique() == 39

expected = pd.MultiIndex.from_frame(
    official[ID]
)

truth = official.set_index(ID).D

for model, g in combined.groupby("modelo"):

    actual = pd.MultiIndex.from_frame(g[ID])

    assert len(g) == len(expected)
    assert actual.is_unique
    assert actual.difference(expected).empty

    assert np.allclose(
        g.D.to_numpy(),
        truth.reindex(actual).to_numpy()
    )


# =====================================================
# 10. METRICAS PREDICTIVAS
# =====================================================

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
global_rows = []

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

        for cut, z in q.groupby("corte"):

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

global_ranking = pd.DataFrame(
    global_rows
).sort_values("WAPE_pct")

section("RANKING DE REDES NEURONALES")

print(
    ranking.loc[ranking.modelo.isin(MODELS)]
    .round(4)
    .to_string(index=False)
)

section("MEJORES 10 MODELOS POR HORIZONTE")

print(
    ranking.groupby("h")
    .head(10)
    .round(4)
    .to_string(index=False)
)

section("RANKING GLOBAL")

print(
    global_ranking.head(15)
    .round(4)
    .to_string(index=False)
)


# =====================================================
# 11. ESTABILIDAD TEMPORAL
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
    paired.WAPE_referencia-paired.WAPE_pct
)

paired["gana"] = paired.mejora_pp > 1e-9

stability = paired.groupby(
    ["modelo", "h"]
).agg(
    WAPE_medio=("WAPE_pct", "mean"),
    WAPE_std=("WAPE_pct", "std"),
    WAPE_max=("WAPE_pct", "max"),
    cortes_ganados=("gana", "sum")
).reset_index().sort_values(
    ["h", "WAPE_medio"]
)

section("ROBUSTEZ TEMPORAL DE DEEP LEARNING")

print(
    stability.loc[stability.modelo.isin(MODELS)]
    .round(4)
    .to_string(index=False)
)


# =====================================================
# 12. CONTRAFACTUAL DE HORIZONTES
# =====================================================

h2 = validation.loc[
    validation.h.eq(2)
].copy()

h1 = wide.loc[
    wide.h.eq(1),
    KEY+["corte"]+MODELS
]

counter_data = h2.merge(
    h1,
    on=KEY+["corte"],
    suffixes=("_H2", "_H1"),
    validate="one_to_one"
)

assert len(counter_data) == 1286

counter_rows = []

for model in MODELS:

    d = counter_data.D

    correct = (
        100*(counter_data[model+"_H2"]-d)
        .abs().sum()/d.sum()
    )

    wrong = (
        100*(counter_data[model+"_H1"]-d)
        .abs().sum()/d.sum()
    )

    counter_rows.append({
        "modelo": model,
        "WAPE_correcto_H2": correct,
        "WAPE_H1_aplicado_H2": wrong,
        "diferencia_pp": wrong-correct
    })

counter = pd.DataFrame(counter_rows)

section("CONTRAFACTUAL DE HORIZONTES")

print(counter.round(4).to_string(index=False))


# =====================================================
# 13. OPTIMIZACION ECONOMICA CONTINUA
# =====================================================

economic_rows = []

for model, g in combined.groupby("modelo"):

    z = g.merge(
        cost,
        on="producto",
        validate="many_to_one"
    )

    D = z.D.to_numpy()
    F = z.F.to_numpy()
    C = z.costo_unitario.to_numpy()

    ratios = np.divide(
        D,
        F,
        out=np.full(len(D), np.inf),
        where=F > 0
    )

    ordered = np.sort(ratios)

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
            "servicio_pct": 100*np.mean(Q >= D),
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

section("RANKING ECONOMICO")

for alpha in [85, 90, 95]:

    print(f"\nOBJETIVO: {alpha}%")

    z = economic.loc[
        economic.objetivo_pct.eq(alpha)
    ]

    print(z.head(10).round(4).to_string(index=False))

    rf = z.loc[
        z.modelo.eq("random_forest_directo")
    ].iloc[0]

    best_dl = z.loc[
        z.modelo.isin(MODELS)
        & z.factible.eq(True)
    ].iloc[0]

    saving = (
        rf.capital_parado-best_dl.capital_parado
    )

    print("Mejor red:", best_dl.modelo)

    print(
        f"Ahorro frente a Random Forest: "
        f"${saving:,.2f}"
    )


# =====================================================
# 14. CORRELACION DE ERRORES
# =====================================================

selected = [
    "media_exponencial",
    "random_forest_directo",
    "extra_trees_directo",
    "lightgbm_multiplicativo",
    "catboost_multiplicativo"
]+MODELS

errors = combined.loc[
    combined.modelo.isin(selected)
].copy()

errors["error"] = errors.F-errors.D

errors = errors.pivot(
    index=ID,
    columns="modelo",
    values="error"
)

correlation = errors.corr()

section("DIVERSIDAD DE ERRORES")

print(
    correlation.round(4).to_string()
)


# =====================================================
# 15. PRONOSTICOS FINALES
# =====================================================

final = final_keys[
    ID+["objetivo"]
].merge(
    wide[ID+MODELS],
    on=ID,
    validate="one_to_one"
)

old_final = pd.read_csv(
    ML / "05_pronosticos_finales.csv"
)

old_models = sorted(
    previous.modelo.unique()
)

final = final.merge(
    old_final[ID+old_models],
    on=ID,
    validate="one_to_one"
)

assert len(final) == 1700
assert not final.duplicated(KEY).any()

assert np.isfinite(
    final[MODELS+old_models].to_numpy()
).all()

assert final.groupby("h").size().to_dict() == {
    1: 1418,
    2: 282
}


# =====================================================
# 16. EXPORTACION
# =====================================================

tables = {
    "06_predicciones_multihorizonte": wide,
    "06_predicciones_dl": long,
    "06_predicciones_consolidadas": combined,
    "06_ranking": ranking,
    "06_ranking_global": global_ranking,
    "06_metricas_cortes": cut_metrics,
    "06_estabilidad": stability,
    "06_contrafactual": counter,
    "06_economia": economic,
    "06_pronosticos_finales": final
}

for name, table in tables.items():

    table.to_csv(
        OUT / f"{name}.csv",
        index=False
    )

correlation.to_csv(
    OUT / "06_correlacion_errores.csv"
)

config = {
    "seed": SEED,
    "epochs": EPOCHS,
    "batch": BATCH,
    "learning_rate": LR,
    "window": WINDOW,
    "device": str(DEVICE),
    "predictors": PREDICTORS,
    "sequence_lags": LAGS,
    "models": MODELS,
    "torch_version": str(torch.__version__)
}

(OUT / "06_configuracion.json").write_text(
    json.dumps(config, indent=2),
    encoding="utf-8"
)


# =====================================================
# 17. FIGURAS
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

    g = ranking.loc[
        ranking.h.eq(h)
    ].head(18).sort_values(
        "WAPE_pct",
        ascending=False
    )

    plt.figure(figsize=(11, 8))

    plt.barh(
        g.modelo,
        g.WAPE_pct,
        color=[
            GREEN if m in MODELS
            else BLUE
            for m in g.modelo
        ]
    )

    plt.xlabel("WAPE (%)")
    plt.title(f"Ranking consolidado - H{h}")

    savefig(f"06_ranking_H{h}.png")


    plt.figure(figsize=(11, 5))

    for model in MODELS+["media_exponencial"]:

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
    plt.xlabel("Corte temporal")
    plt.title(f"Estabilidad Deep Learning - H{h}")
    plt.legend(fontsize=8)

    savefig(f"06_estabilidad_H{h}.png")


for alpha in [90, 95]:

    g = economic.loc[
        economic.objetivo_pct.eq(alpha)
        & economic.factible.eq(True)
    ].head(15).sort_values(
        "capital_parado",
        ascending=False
    )

    plt.figure(figsize=(11, 7))

    plt.barh(
        g.modelo,
        g.capital_parado,
        color=[
            GREEN if m in MODELS
            else BLUE
            for m in g.modelo
        ]
    )

    plt.ticklabel_format(
        style="plain",
        axis="x"
    )

    plt.xlabel("Capital parado acumulado (USD)")
    plt.title(f"Eficiencia economica - Servicio {alpha}%")

    savefig(f"06_economia_{alpha}.png")


history = pd.DataFrame(history_rows)

plt.figure(figsize=(10, 5))

for model, g in history.loc[
    history.corte.eq(FINAL_CUT)
].groupby("modelo"):

    plt.plot(
        g.epoca,
        g.WAPE_train_online_pct,
        label=model
    )

plt.xlabel("Epoca")
plt.ylabel("WAPE de entrenamiento online (%)")
plt.title("Curvas de aprendizaje - Septiembre")
plt.legend(fontsize=8)

savefig("06_curvas_entrenamiento.png")


plt.figure(figsize=(11, 9))

plt.imshow(
    correlation.to_numpy(),
    vmin=-1,
    vmax=1,
    cmap="RdBu_r"
)

plt.colorbar(label="Correlacion de Pearson")

plt.xticks(
    np.arange(len(correlation)),
    correlation.columns,
    rotation=65,
    ha="right"
)

plt.yticks(
    np.arange(len(correlation)),
    correlation.index
)

for i in range(len(correlation)):

    for j in range(len(correlation)):

        plt.text(
            j, i,
            f"{correlation.iloc[i,j]:.2f}",
            ha="center",
            va="center",
            fontsize=8
        )

plt.title("Correlacion de errores predictivos")

savefig("06_correlacion_errores.png")


# =====================================================
# 18. RESUMEN
# =====================================================

section("FASE 6 COMPLETADA")

print("Arquitecturas neuronales: 4")
print("Candidatos Deep Learning:", len(MODELS))
print("Ajustes realizados:", len(timings))
print("Metodos acumulados:", combined.modelo.nunique())
print("Pronosticos DL:", len(long))
print("Pronosticos acumulados:", len(combined))
print("Series finales:", len(final))
print("Dispositivo:", DEVICE)

print("\nCONTROL METODOLOGICO")
print("1. Etiquetas conocidas al corte.")
print("2. Preprocesamiento ajustado por corte.")
print("3. Secuencias de orden cronologico.")
print("4. Ausencias representadas por mascaras.")
print("5. Pronosticos positivos mediante Softplus.")
print("6. Perdida absoluta en escala original.")
print("7. Epocas fijas, sin consultar validacion futura.")
print("8. Mismos casos de validacion para todos.")
print("9. Economia retrospectiva exploratoria.")
print("10. Pedido definitivo no generado.")

print("\nTablas:", OUT)
print("Figuras:", FIG)
print("Modelos:", MODELDIR)
