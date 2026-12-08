"""
Ядро системи прогнозування відтоку і вибору пропозиції утримання.

Конвеєр:
  1. prepare()        — перевірка й очищення CSV (формат Telco Customer Churn)
  2. train()          — нейромережа Dense(30, ReLU) → Dense(1, sigmoid):
                        спершу поділ на навчальну/тестову частини, SMOTE лише на навчальній,
                        рання зупинка за помилкою на реальних клієнтах
     load_model()     — або готова модель (для файлу без колонки Churn)
  3. score()          — ризик відтоку для кожного клієнта
  4. recommend()      — для клієнтів з ризиком ≥ порогу: причини ризику і найвигідніша пропозиція
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config as C


# ======================================================================
# 1. Дані
# ======================================================================
class DataError(ValueError):
    """Файл не підходить: людське пояснення для сайту."""


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    missing = [c for c in C.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise DataError("У файлі бракує колонок: " + ", ".join(missing))
    if "customerID" not in df.columns:
        df.insert(0, "customerID", [f"row-{i + 1}" for i in range(len(df))])
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
    df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["TotalCharges", "MonthlyCharges", "tenure"]).reset_index(drop=True)
    df.attrs["dropped"] = before - len(df)
    if "Churn" in df.columns:
        df["Churn"] = df["Churn"].astype(str).str.strip().map(
            {"Yes": 1, "No": 0, "1": 1, "0": 0, "True": 1, "False": 0})
        if df["Churn"].isna().any():
            raise DataError("Колонка Churn має містити лише Yes/No (або 1/0)")
        df["Churn"] = df["Churn"].astype(int)
    return df


def has_labels(df: pd.DataFrame) -> bool:
    return "Churn" in df.columns


def feature_names(df: pd.DataFrame) -> list[str]:
    """Ті самі 30 ознак, що й у першій версії програми (one-hot, drop_first=True)."""
    x = pd.get_dummies(df[C.REQUIRED_COLUMNS], drop_first=True)
    return list(x.columns)


def encode(df: pd.DataFrame, features: list[str]) -> np.ndarray:
    """Перетворює клієнтів на числові ознаки; працює і для одного рядка."""
    x = pd.get_dummies(df[C.REQUIRED_COLUMNS], drop_first=False)
    return x.reindex(columns=features, fill_value=0).astype(float).to_numpy()


# ======================================================================
# 2. Модель
# ======================================================================
@dataclass
class Model:
    net: object
    scaler: object
    features: list[str]
    metrics: dict = field(default_factory=dict)
    history: dict = field(default_factory=dict)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.net.predict(self.scaler.transform(encode(df, self.features)), verbose=0).ravel()


def _build_net(n: int):
    from tensorflow import keras
    net = keras.Sequential([
        keras.Input(shape=(n,)),
        keras.layers.Dense(n, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    net.compile(optimizer="adam", loss="binary_crossentropy", metrics=["accuracy"])
    return net


def train(df: pd.DataFrame, progress=None) -> tuple[Model, pd.DataFrame]:
    """Навчає модель на файлі з Churn. Повертає модель і тестових клієнтів з ризиком."""
    from imblearn.over_sampling import SMOTE
    from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                                 recall_score, roc_auc_score)
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import MinMaxScaler
    from tensorflow import keras

    if len(df) < 200 or df["Churn"].nunique() < 2:
        raise DataError("Для навчання потрібно щонайменше 200 клієнтів і обидва класи Churn (Yes і No)")
    keras.utils.set_random_seed(C.SEED)
    features = feature_names(df)
    X = encode(df, features)
    y = df["Churn"].to_numpy()
    idx = np.arange(len(df))
    idx_tr, idx_te = train_test_split(idx, test_size=C.TEST_SIZE, stratify=y, random_state=C.SEED)
    idx_fit, idx_val = train_test_split(idx_tr, test_size=C.VAL_SIZE, stratify=y[idx_tr], random_state=C.SEED)

    scaler = MinMaxScaler().fit(X[idx_fit])
    X_fit, X_val, X_te = (scaler.transform(X[i]) for i in (idx_fit, idx_val, idx_te))
    X_res, y_res = SMOTE(random_state=C.SEED).fit_resample(X_fit, y[idx_fit])

    net = _build_net(X.shape[1])
    callbacks = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=C.PATIENCE,
                                               restore_best_weights=True)]
    if progress is not None:
        callbacks.append(keras.callbacks.LambdaCallback(
            on_epoch_end=lambda e, logs: progress(e + 1, logs)))
    hist = net.fit(X_res, y_res, validation_data=(X_val, y[idx_val]), epochs=C.EPOCHS_MAX,
                   callbacks=callbacks, verbose=0)

    p = net.predict(X_te, verbose=0).ravel()
    y_te = y[idx_te]
    y_hat = (p >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, y_hat).ravel()
    metrics = {
        "roc_auc": float(roc_auc_score(y_te, p)), "recall": float(recall_score(y_te, y_hat)),
        "precision": float(precision_score(y_te, y_hat)), "f1": float(f1_score(y_te, y_hat)),
        "accuracy": float(accuracy_score(y_te, y_hat)),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "epochs": len(hist.history["loss"]),
        "best_epoch": int(np.argmin(hist.history["val_loss"]) + 1),
        "n_clients": int(len(df)), "n_train": int(len(idx_fit)), "n_val": int(len(idx_val)),
        "n_test": int(len(idx_te)), "n_smote": int(len(y_res)), "churn_rate": float(y.mean()),
    }
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    model = Model(net, scaler, features, metrics, history)
    test = df.iloc[idx_te].copy().reset_index(drop=True)
    test["risk"] = p
    return model, test


def save_model(model: Model, path=C.MODEL_DIR):
    path.mkdir(exist_ok=True)
    model.net.save(path / "model.keras")
    with open(path / "scaler.pkl", "wb") as f:
        pickle.dump(model.scaler, f)
    (path / "meta.json").write_text(json.dumps(
        {"features": model.features, "metrics": model.metrics, "history": model.history},
        ensure_ascii=False, indent=1))


def load_model(path=C.MODEL_DIR) -> Model | None:
    if not (path / "model.keras").exists():
        return None
    from tensorflow import keras
    with open(path / "scaler.pkl", "rb") as f:
        scaler = pickle.load(f)
    meta = json.loads((path / "meta.json").read_text())
    return Model(keras.models.load_model(path / "model.keras"), scaler,
                 meta["features"], meta.get("metrics", {}), meta.get("history", {}))


# ======================================================================
# 3–4. Ризикові клієнти, причини і вибір пропозиції
# ======================================================================
def recommend(model: Model, clients: pd.DataFrame, threshold: float, eco: dict) -> pd.DataFrame:
    """
    Для кожного клієнта з ризиком ≥ порогу:
      * по черзі «застосовуємо» кожну допустиму пропозицію (змінюємо відповідну ознаку)
        і дивимося, наскільки впаде ризик за оцінкою нейромережі — це причини ризику;
      * вигода = зниження ризику × місячний платіж × горизонт − вартість − контакт;
      * обираємо пропозицію з найбільшою вигодою (або «нічого», якщо жодна не окупається).
    """
    risky = clients[clients["risk"] >= threshold].reset_index(drop=True)
    if risky.empty:
        return pd.DataFrame()

    variants, meta = [], []
    for i, r in risky.iterrows():
        for oid, o in C.OFFERS.items():
            if o["eligible"](r):
                v = r.copy()
                for col, val in o["apply"].items():
                    v[col] = val
                variants.append(v)
                meta.append((i, oid))
    new_risk = model.predict(pd.DataFrame(variants)) if variants else np.array([])

    effects = {}   # i -> list of (offer, drop, cost, value)
    for (i, oid), nr in zip(meta, new_risk):
        r = risky.loc[i]
        drop = max(0.0, float(r["risk"] - nr))
        cost = C.offer_cost(oid, r["MonthlyCharges"], eco) + eco["contact_cost"]
        value = drop * r["MonthlyCharges"] * eco["horizon_months"] - cost
        effects.setdefault(i, []).append((oid, drop, cost, value))

    rows = []
    for i, r in risky.iterrows():
        eff = effects.get(i, [])
        singles = sorted([e for e in eff if e[0] != "welcome_pack"], key=lambda e: -e[1])
        reasons = [(C.OFFERS[o]["reason"], d) for o, d, _, _ in singles if d >= 0.01][:3]
        best = max(eff, key=lambda e: e[3], default=None)
        if best is None or best[3] <= 0:
            offer, drop, cost, value = "no_action", 0.0, 0.0, 0.0
        else:
            offer, drop, cost, value = best
        rows.append({
            "customerID": r["customerID"],
            "risk": float(r["risk"]),
            "churn_actual": int(r["Churn"]) if "Churn" in r and pd.notna(r["Churn"]) else None,
            "tenure": int(r["tenure"]),
            "contract": r["Contract"],
            "internet": r["InternetService"],
            "payment": r["PaymentMethod"],
            "monthly": float(r["MonthlyCharges"]),
            "reasons": reasons,
            "offer": offer,
            "offer_name": C.OFFERS[offer]["name"] if offer in C.OFFERS else C.NO_ACTION["name"],
            "offer_short": C.OFFERS[offer]["short"] if offer in C.OFFERS else C.NO_ACTION["short"],
            "risk_drop": drop,
            "cost": cost,
            "value": value,
        })
    return pd.DataFrame(rows).sort_values("risk", ascending=False).reset_index(drop=True)


def reasons_text(reasons) -> str:
    return "; ".join(f"{name} (−{100 * d:.0f} п.п.)" for name, d in reasons) or "—"
