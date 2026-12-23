"""Partie I - Préparation du dataset Adult Income (UCI / OpenML).

Tâche : prédire si le revenu annuel d'une personne dépasse 50 000 $ (classe 1)
à partir de 14 variables socio-démographiques (recensement américain de 1994).

Pipeline (dans cet ordre, pour éviter toute fuite d'information) :
    1. load_raw()          : téléchargement (mis en cache dans data/)
    2. clean()             : normalisation des chaînes, '?' -> NaN, doublons, cible binaire
    3. stratified_split()  : 70 / 15 / 15 stratifié sur la cible
    4. build_preprocessor(): imputation + encodage + normalisation, APPRIS SUR LE TRAIN SEUL
    5. make_loaders()      : tenseurs PyTorch + DataLoader reproductibles
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset

# --------------------------------------------------------------------------
# Description des colonnes (noms de la version OpenML "adult", version 2)
# --------------------------------------------------------------------------
TARGET = "class"

# Variables numériques très asymétriques (majorité de zéros, longue queue) :
# on applique log(1 + x) avant la standardisation.
SKEWED_NUMERIC = ["capital-gain", "capital-loss"]
# Autres variables numériques : standardisation simple.
NUMERIC = ["age", "education-num", "hours-per-week"]
CATEGORICAL = [
    "workclass", "marital-status", "occupation", "relationship",
    "race", "sex", "native-country",
]
# Colonnes écartées (choix justifiés dans le rapport) :
#  - fnlwgt    : poids d'échantillonnage du recensement, pas une caractéristique de l'individu ;
#  - education : redondante avec education-num (correspondance un-pour-un).
DROPPED = ["fnlwgt", "education"]

MISSING_TOKEN = "Inconnu"   # catégorie explicite pour les valeurs manquantes


# --------------------------------------------------------------------------
# 1. Chargement
# --------------------------------------------------------------------------
def load_raw(data_home: str = "data") -> pd.DataFrame:
    """Télécharge Adult depuis OpenML (48 842 lignes) et le met en cache dans data_home."""
    from sklearn.datasets import fetch_openml

    bunch = fetch_openml(name="adult", version=2, as_frame=True, data_home=data_home)
    return bunch.frame.copy()


# --------------------------------------------------------------------------
# 2. Nettoyage
# --------------------------------------------------------------------------
def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Nettoie le DataFrame brut et renvoie (df_propre, rapport_de_nettoyage).

    Ce nettoyage n'utilise AUCUNE statistique apprise (moyenne, mode...) : il peut donc
    être fait avant le split sans fuite d'information.
    """
    df = df.copy()
    report = {"n_lignes_brutes": len(df)}

    # (a) Colonnes catégorielles -> chaînes "object" propres (espaces retirés).
    #     Dans les fichiers UCI d'origine, les manquants sont codés par '?'.
    for col in CATEGORICAL + ["education", TARGET]:
        s = df[col].astype("object")
        s = s.where(s.isna(), s.astype(str).str.strip())
        df[col] = s.replace("?", np.nan)

    # (b) Cible binaire. Le fichier de test UCI écrit '>50K.' (avec un point) : on le retire.
    labels = df[TARGET].str.rstrip(".")
    report["modalites_cible"] = sorted(labels.dropna().unique().tolist())
    df[TARGET] = (labels == ">50K").astype(np.int64)

    # (c) Valeurs manquantes par colonne (AVANT imputation, pour le rapport).
    report["manquants_par_colonne"] = df.isna().sum()[lambda s: s > 0].to_dict()
    report["lignes_avec_manquant"] = int(df.isna().any(axis=1).sum())

    # (d) Doublons exacts : un même individu dans train ET test gonflerait la performance.
    n_dup = int(df.duplicated().sum())
    df = df.drop_duplicates().reset_index(drop=True)
    report["doublons_supprimes"] = n_dup

    # (e) Suppression des colonnes écartées.
    df = df.drop(columns=DROPPED)
    report["n_lignes_finales"] = len(df)
    return df, report


# --------------------------------------------------------------------------
# 3. Split stratifié 70 / 15 / 15
# --------------------------------------------------------------------------
def stratified_split(df: pd.DataFrame, seed: int = 42,
                     val_size: float = 0.15, test_size: float = 0.15):
    """Découpe en train / validation / test en conservant la proportion de chaque classe.

    Étape 1 : 70 % train  | 30 % reste      (stratifié)
    Étape 2 : reste -> 50 % validation | 50 % test (stratifié) => 15 % / 15 % du total
    """
    X = df.drop(columns=[TARGET])
    y = df[TARGET].to_numpy()

    holdout = val_size + test_size
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=holdout, stratify=y, random_state=seed)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=test_size / holdout, stratify=y_tmp, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


# --------------------------------------------------------------------------
# 4. Prétraitement (appris sur le train seul)
# --------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Construit le transformateur colonne par colonne (non encore ajusté).

    - numériques asymétriques : médiane -> log1p -> standardisation
    - numériques              : médiane -> standardisation  z = (x - mu_train) / sigma_train
    - catégorielles           : manquant -> 'Inconnu' -> one-hot
      (handle_unknown='ignore' : une modalité absente du train devient un vecteur nul)
    """
    skewed = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scaler", StandardScaler()),
    ])
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=MISSING_TOKEN)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("skewed", skewed, SKEWED_NUMERIC),
        ("num", numeric, NUMERIC),
        ("cat", categorical, CATEGORICAL),
    ])


@dataclass
class AdultData:
    """Conteneur des données prêtes pour PyTorch (matrices float32, cibles int64)."""
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    preprocessor: ColumnTransformer

    @property
    def n_features(self) -> int:
        return self.X_train.shape[1]


def prepare_adult(data_home: str = "data", seed: int = 42) -> tuple[AdultData, dict]:
    """Enchaîne chargement, nettoyage, split et prétraitement. Renvoie (données, rapport)."""
    df, report = clean(load_raw(data_home))
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(df, seed=seed)

    pre = build_preprocessor()
    # fit_transform UNIQUEMENT sur le train : médianes, moyennes, écarts-types et
    # modalités one-hot sont estimés sans jamais voir la validation ni le test.
    Xtr = pre.fit_transform(X_train).astype(np.float32)
    Xva = pre.transform(X_val).astype(np.float32)
    Xte = pre.transform(X_test).astype(np.float32)

    data = AdultData(Xtr, Xva, Xte, y_train, y_val, y_test,
                     list(pre.get_feature_names_out()), pre)
    return data, report


# --------------------------------------------------------------------------
# 5. Tenseurs et DataLoader
# --------------------------------------------------------------------------
def make_loaders(data: AdultData, batch_size: int = 256, seed: int = 42):
    """Construit les DataLoader train / val / test.

    - Le train est mélangé à chaque époque, avec un générateur dédié et graine fixée
      (même ordre de mini-lots d'une exécution à l'autre).
    - Validation et test ne sont pas mélangés (l'ordre n'influence pas l'évaluation).
    - Les tenseurs restent sur CPU ici ; ils seront envoyés sur le device dans la
      boucle d'entraînement, lot par lot (x.to(device)).
    """
    def to_ds(X, y):
        return TensorDataset(torch.from_numpy(X), torch.from_numpy(y).float())

    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(to_ds(data.X_train, data.y_train), batch_size=batch_size,
                              shuffle=True, generator=g)
    val_loader = DataLoader(to_ds(data.X_val, data.y_val), batch_size=1024, shuffle=False)
    test_loader = DataLoader(to_ds(data.X_test, data.y_test), batch_size=1024, shuffle=False)
    return train_loader, val_loader, test_loader


def class_balance_table(data: AdultData) -> pd.DataFrame:
    """Effectifs et proportion de la classe positive (>50K) dans chaque sous-ensemble."""
    rows = []
    for name, y in [("train", data.y_train), ("validation", data.y_val), ("test", data.y_test)]:
        rows.append({"split": name, "n": len(y), "n_>50K": int(y.sum()),
                     "proportion_>50K": round(float(y.mean()), 4)})
    return pd.DataFrame(rows).set_index("split")
