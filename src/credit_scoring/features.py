"""Jointure des tables Home Credit et feature engineering.

Adapté du kernel Kaggle « LightGBM with simple features » (Aguiar, 2018) :
https://www.kaggle.com/code/jsaguiar/lightgbm-with-simple-features

Ce qui est repris : la logique d'agrégation par client de chaque table secondaire (min / max / moyenne / somme)
et les ratios métier (annuité / revenu, crédit / prix du bien, etc.).

Ce qui est adapté au projet :
- seul ``application_train`` est utilisé : ``application_test`` n'a pas de cible, il ne sert à rien pour
  entraîner et évaluer le modèle (le kernel les concaténait pour une soumission Kaggle) ;
- compatibilité pandas 3 (chaînes de type ``str`` au lieu de ``object``, pas de ``inplace`` chaîné) ;
- les valeurs infinies créées par les divisions par zéro sont remplacées par ``NaN`` ;
- les noms de colonnes sont nettoyés (LightGBM et MLflow refusent les caractères spéciaux) ;
- les colonnes quasi constantes ou presque entièrement vides sont supprimées à la fin.

Aucune agrégation n'utilise la cible : il n'y a donc pas de fuite de données entre clients.
"""

from __future__ import annotations

import gc
import re
from pathlib import Path

import numpy as np
import pandas as pd

ID = "SK_ID_CURR"
TARGET = "TARGET"
DAYS_EMPLOYED_ANOMALY = 365243  # valeur sentinelle (≈ 1 000 ans) qui code « sans emploi / retraité »


def _categorical_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]


def one_hot_encoder(df: pd.DataFrame, nan_as_category: bool = True) -> tuple[pd.DataFrame, list[str]]:
    """Encode en one-hot les colonnes textuelles et renvoie la liste des nouvelles colonnes."""
    original = list(df.columns)
    categorical = _categorical_columns(df)
    df = pd.get_dummies(df, columns=categorical, dummy_na=nan_as_category, dtype=np.uint8)
    return df, [c for c in df.columns if c not in original]


def application(raw_dir: Path) -> pd.DataFrame:
    df = pd.read_csv(raw_dir / "application_train.csv")
    # 4 clients au genre inconnu : bruit, supprimés comme dans le kernel
    df = df[df["CODE_GENDER"] != "XNA"].copy()

    # Variables binaires : encodage 0/1
    for col in ["CODE_GENDER", "FLAG_OWN_CAR", "FLAG_OWN_REALTY"]:
        df[col], _ = pd.factorize(df[col])
    df, _ = one_hot_encoder(df, nan_as_category=False)

    df["DAYS_EMPLOYED_ANOM"] = (df["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY).astype(np.uint8)
    df["DAYS_EMPLOYED"] = df["DAYS_EMPLOYED"].replace(DAYS_EMPLOYED_ANOMALY, np.nan)

    # Ratios métier
    df["DAYS_EMPLOYED_PERC"] = df["DAYS_EMPLOYED"] / df["DAYS_BIRTH"]
    df["INCOME_CREDIT_PERC"] = df["AMT_INCOME_TOTAL"] / df["AMT_CREDIT"]
    df["INCOME_PER_PERSON"] = df["AMT_INCOME_TOTAL"] / df["CNT_FAM_MEMBERS"]
    df["ANNUITY_INCOME_PERC"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"]
    df["PAYMENT_RATE"] = df["AMT_ANNUITY"] / df["AMT_CREDIT"]
    df["CREDIT_GOODS_PERC"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"]
    return df


def bureau_and_balance(raw_dir: Path) -> pd.DataFrame:
    bureau = pd.read_csv(raw_dir / "bureau.csv")
    bb = pd.read_csv(raw_dir / "bureau_balance.csv")
    bb, bb_cat = one_hot_encoder(bb)
    bureau, bureau_cat = one_hot_encoder(bureau)

    bb_aggregations = {"MONTHS_BALANCE": ["min", "max", "size"]} | {col: ["mean"] for col in bb_cat}
    bb_agg = bb.groupby("SK_ID_BUREAU").agg(bb_aggregations)
    bb_agg.columns = [f"{c[0]}_{c[1].upper()}" for c in bb_agg.columns]
    bureau = bureau.join(bb_agg, how="left", on="SK_ID_BUREAU").drop(columns="SK_ID_BUREAU")
    del bb, bb_agg
    gc.collect()

    num_aggregations = {
        "DAYS_CREDIT": ["min", "max", "mean", "var"],
        "DAYS_CREDIT_ENDDATE": ["min", "max", "mean"],
        "DAYS_CREDIT_UPDATE": ["mean"],
        "CREDIT_DAY_OVERDUE": ["max", "mean"],
        "AMT_CREDIT_MAX_OVERDUE": ["mean"],
        "AMT_CREDIT_SUM": ["max", "mean", "sum"],
        "AMT_CREDIT_SUM_DEBT": ["max", "mean", "sum"],
        "AMT_CREDIT_SUM_OVERDUE": ["mean"],
        "AMT_CREDIT_SUM_LIMIT": ["mean", "sum"],
        "AMT_ANNUITY": ["max", "mean"],
        "CNT_CREDIT_PROLONG": ["sum"],
        "MONTHS_BALANCE_MIN": ["min"],
        "MONTHS_BALANCE_MAX": ["max"],
        "MONTHS_BALANCE_SIZE": ["mean", "sum"],
    }
    cat_aggregations = {cat: ["mean"] for cat in bureau_cat} | {f"{cat}_MEAN": ["mean"] for cat in bb_cat}

    def _agg(frame: pd.DataFrame, aggregations: dict, prefix: str) -> pd.DataFrame:
        out = frame.groupby(ID).agg(aggregations)
        out.columns = pd.Index([f"{prefix}{c[0]}_{c[1].upper()}" for c in out.columns])
        return out

    bureau_agg = _agg(bureau, num_aggregations | cat_aggregations, "BURO_")
    active = _agg(bureau[bureau["CREDIT_ACTIVE_Active"] == 1], num_aggregations, "ACTIVE_")
    closed = _agg(bureau[bureau["CREDIT_ACTIVE_Closed"] == 1], num_aggregations, "CLOSED_")
    return bureau_agg.join(active, how="left").join(closed, how="left")


def previous_applications(raw_dir: Path) -> pd.DataFrame:
    prev = pd.read_csv(raw_dir / "previous_application.csv")
    prev, cat_cols = one_hot_encoder(prev, nan_as_category=True)
    # Valeurs sentinelles 365243 → NaN
    for col in [
        "DAYS_FIRST_DRAWING",
        "DAYS_FIRST_DUE",
        "DAYS_LAST_DUE_1ST_VERSION",
        "DAYS_LAST_DUE",
        "DAYS_TERMINATION",
    ]:
        prev[col] = prev[col].replace(DAYS_EMPLOYED_ANOMALY, np.nan)
    prev["APP_CREDIT_PERC"] = prev["AMT_APPLICATION"] / prev["AMT_CREDIT"]

    num_aggregations = {
        "AMT_ANNUITY": ["min", "max", "mean"],
        "AMT_APPLICATION": ["min", "max", "mean"],
        "AMT_CREDIT": ["min", "max", "mean"],
        "APP_CREDIT_PERC": ["min", "max", "mean", "var"],
        "AMT_DOWN_PAYMENT": ["min", "max", "mean"],
        "AMT_GOODS_PRICE": ["min", "max", "mean"],
        "HOUR_APPR_PROCESS_START": ["min", "max", "mean"],
        "RATE_DOWN_PAYMENT": ["min", "max", "mean"],
        "DAYS_DECISION": ["min", "max", "mean"],
        "CNT_PAYMENT": ["mean", "sum"],
    }
    cat_aggregations = {cat: ["mean"] for cat in cat_cols}

    def _agg(frame: pd.DataFrame, aggregations: dict, prefix: str) -> pd.DataFrame:
        out = frame.groupby(ID).agg(aggregations)
        out.columns = pd.Index([f"{prefix}{c[0]}_{c[1].upper()}" for c in out.columns])
        return out

    prev_agg = _agg(prev, num_aggregations | cat_aggregations, "PREV_")
    approved = _agg(prev[prev["NAME_CONTRACT_STATUS_Approved"] == 1], num_aggregations, "APPROVED_")
    refused = _agg(prev[prev["NAME_CONTRACT_STATUS_Refused"] == 1], num_aggregations, "REFUSED_")
    return prev_agg.join(approved, how="left").join(refused, how="left")


def pos_cash(raw_dir: Path) -> pd.DataFrame:
    pos = pd.read_csv(raw_dir / "POS_CASH_balance.csv")
    pos, cat_cols = one_hot_encoder(pos, nan_as_category=True)
    aggregations = {
        "MONTHS_BALANCE": ["max", "mean", "size"],
        "SK_DPD": ["max", "mean"],
        "SK_DPD_DEF": ["max", "mean"],
    } | {cat: ["mean"] for cat in cat_cols}
    pos_agg = pos.groupby(ID).agg(aggregations)
    pos_agg.columns = pd.Index([f"POS_{c[0]}_{c[1].upper()}" for c in pos_agg.columns])
    pos_agg["POS_COUNT"] = pos.groupby(ID).size()
    return pos_agg


def installments_payments(raw_dir: Path) -> pd.DataFrame:
    ins = pd.read_csv(raw_dir / "installments_payments.csv")
    ins, cat_cols = one_hot_encoder(ins, nan_as_category=True)
    ins["PAYMENT_PERC"] = ins["AMT_PAYMENT"] / ins["AMT_INSTALMENT"]
    ins["PAYMENT_DIFF"] = ins["AMT_INSTALMENT"] - ins["AMT_PAYMENT"]
    # Jours de retard (DPD) et d'avance (DBD), bornés à 0
    ins["DPD"] = (ins["DAYS_ENTRY_PAYMENT"] - ins["DAYS_INSTALMENT"]).clip(lower=0)
    ins["DBD"] = (ins["DAYS_INSTALMENT"] - ins["DAYS_ENTRY_PAYMENT"]).clip(lower=0)
    aggregations = {
        "NUM_INSTALMENT_VERSION": ["nunique"],
        "DPD": ["max", "mean", "sum"],
        "DBD": ["max", "mean", "sum"],
        "PAYMENT_PERC": ["max", "mean", "sum", "var"],
        "PAYMENT_DIFF": ["max", "mean", "sum", "var"],
        "AMT_INSTALMENT": ["max", "mean", "sum"],
        "AMT_PAYMENT": ["min", "max", "mean", "sum"],
        "DAYS_ENTRY_PAYMENT": ["max", "mean", "sum"],
    } | {cat: ["mean"] for cat in cat_cols}
    ins_agg = ins.groupby(ID).agg(aggregations)
    ins_agg.columns = pd.Index([f"INSTAL_{c[0]}_{c[1].upper()}" for c in ins_agg.columns])
    ins_agg["INSTAL_COUNT"] = ins.groupby(ID).size()
    return ins_agg


def credit_card_balance(raw_dir: Path) -> pd.DataFrame:
    cc = pd.read_csv(raw_dir / "credit_card_balance.csv")
    cc, _ = one_hot_encoder(cc, nan_as_category=True)
    cc = cc.drop(columns="SK_ID_PREV")
    cc_agg = cc.groupby(ID).agg(["min", "max", "mean", "sum", "var"])
    cc_agg.columns = pd.Index([f"CC_{c[0]}_{c[1].upper()}" for c in cc_agg.columns])
    cc_agg["CC_COUNT"] = cc.groupby(ID).size()
    return cc_agg


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Remplace les caractères spéciaux (espaces, virgules, « / »…) par « _ »."""
    names = [re.sub(r"[^0-9A-Za-z_]+", "_", c).strip("_") for c in df.columns]
    if len(set(names)) != len(names):
        raise ValueError("Le nettoyage des noms de colonnes crée des doublons")
    df.columns = names
    return df


def drop_uninformative(df: pd.DataFrame, max_missing: float = 0.95) -> pd.DataFrame:
    """Supprime les colonnes presque entièrement vides ou constantes (hors identifiant et cible)."""
    features = df.columns.difference([ID, TARGET])
    missing = df[features].isna().mean()
    constant = df[features].nunique(dropna=True) <= 1
    to_drop = missing.index[(missing > max_missing) | constant]
    return df.drop(columns=to_drop)


def build_features(raw_dir: Path) -> pd.DataFrame:
    """Construit la table finale : une ligne par client de ``application_train``."""
    raw_dir = Path(raw_dir)
    df = application(raw_dir)
    for builder in (bureau_and_balance, previous_applications, pos_cash, installments_payments, credit_card_balance):
        df = df.join(builder(raw_dir), how="left", on=ID)
        gc.collect()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = clean_column_names(df)
    df = drop_uninformative(df)
    float_cols = df.select_dtypes("float64").columns
    df[float_cols] = df[float_cols].astype(np.float32)
    return df.reset_index(drop=True)
