"""Prepara el dataset FRA Form 54 para el módulo A.

Decisiones (variables conocidas antes o después del accidente):
- Solo accidentes desde el 1/6/2011 (cambio de formulario: antes faltan columnas como Signalization).
- Un registro por incidente: el del ferrocarril principal (Joint CD = 1). Los otros son filas
  duplicadas del mismo accidente reportadas por otros ferrocarriles implicados.
- Objetivo: familia de causa = primera letra de Accident Cause Code (T, H, S, E, M).
- La hora ("4:37 PM") se convierte en hora del día (0-23).
- Las columnas de identificadores con fuga (vagón causante, nº de paso a nivel) se convierten
  en indicadores "tiene valor" para el experimento con fuga; el identificador en sí no aporta.

Uso como módulo:
    from src.tabular.prepare_fra import load_fra
    X, y, year = load_fra(leakage=False)
"""

from pathlib import Path

import pandas as pd

from src.tabular import feature_sets as fs

CSV = Path("data/raw/fra/form54.csv")
START_DATE = "2011-06-01"
PRESENCE_FLAGS = ["Causing Car Initials", "First Car Initials", "Grade Crossing ID"]


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(CSV, dtype=str, low_memory=False)
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df[(df["Date"] >= START_DATE) & (df["Joint CD"] == "1")]
    df = df[df["Accident Cause Code"].str[0].isin(list(fs.CAUSE_FAMILIES))]
    return df.reset_index(drop=True)


def hour_of_day(time: pd.Series) -> pd.Series:
    return pd.to_datetime(time, format="%I:%M %p", errors="coerce").dt.hour


def build_features(df: pd.DataFrame, leakage: bool) -> pd.DataFrame:
    numeric = list(fs.PRE_ACCIDENT["numeric"])
    categorical = [c for c in fs.PRE_ACCIDENT["categorical"] if c != "Time"]
    if leakage:
        post = [c for c in fs.POST_ACCIDENT if c not in PRESENCE_FLAGS + ["Narrative"]]
        post_categorical = ["Accident Type", "Accident Type Code", "First Car Loaded", "Causing Car Loaded",
                            "First Car Position", "Causing Car Position"]
        numeric += [c for c in post if c not in post_categorical]
        categorical += [c for c in post_categorical if c in post and c != "Accident Type Code"]

    X = pd.DataFrame(index=df.index)
    for c in numeric:
        X[c] = pd.to_numeric(df[c], errors="coerce")
    X["Hour"] = hour_of_day(df["Time"])
    for c in categorical:
        X[c] = df[c].fillna("missing").astype("category")
    if leakage:
        for c in PRESENCE_FLAGS:
            X[f"has {c}"] = df[c].fillna("").str.strip().ne("").astype(int)
    return X


def load_fra(leakage: bool = False) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Devuelve (X, y, año del accidente)."""
    df = load_raw()
    X = build_features(df, leakage)
    y = df["Accident Cause Code"].str[0].rename("family")
    return X, y, df["Date"].dt.year.rename("year")
