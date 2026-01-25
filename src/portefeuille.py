"""
portefeuille.py
================

Ce module contient les briques "finance" de base pour le projet :
- chargement d'un historique de prix
- calcul de rendements
- métriques de performance (annualisation, Sharpe, drawdown)
- quelques fonctions utiles (covariance, corrélations)

Objectif : garder des fonctions **pures** (entrées -> sorties) afin que
l'application Streamlit reste surtout de l'assemblage / UI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Tuple

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR: int = 252


def charger_prix_csv(path: str) -> pd.DataFrame:
    """
    Charge un CSV de prix au format :
        date, Actif1, Actif2, ...
        2019-01-01, 100.0, 100.0, ...

    Retourne un DataFrame indexé par date (DatetimeIndex) et colonnes = actifs.
    """
    df = pd.read_csv(path)
    if "date" not in df.columns:
        raise ValueError("Le CSV doit contenir une colonne 'date'.")

    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()

    # Petit check : pas de colonnes non numériques
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(how="all")  # retire les lignes vides
    return df


def calculer_rendements(prix: pd.DataFrame, methode: str = "log") -> pd.DataFrame:
    """
    Calcule les rendements à partir d'une table de prix.

    - methode="log" : log-returns (souvent préféré en finance quantitative)
    - methode="simple" : rendements simples (P_t / P_{t-1} - 1)

    Retour : DataFrame de rendements (même colonnes), la première ligne est NaN.
    """
    if methode not in {"log", "simple"}:
        raise ValueError("methode doit être 'log' ou 'simple'.")

    if methode == "log":
        r = np.log(prix).diff()
    else:
        r = prix.pct_change()

    return r


def rendement_portefeuille(rendements: pd.DataFrame, poids: np.ndarray) -> pd.Series:
    """
    Rendement journalier d'un portefeuille (combinaison linéaire de rendements).

    - rendements : DataFrame (dates x actifs)
    - poids : array (n_actifs,), somme ~ 1

    Retour : Series (rendement portefeuille)
    """
    if rendements.shape[1] != len(poids):
        raise ValueError("Dimension incompatible entre rendements et poids.")

    # alignement robuste : on suppose que l'ordre des colonnes est celui des poids
    port = rendements @ poids
    port.name = "portefeuille"
    return port


def courbe_capitalisation(rendements_port: pd.Series, capital_initial: float = 100.0) -> pd.Series:
    """
    Transforme une série de rendements en courbe de capitalisation.

    capital_t = capital_initial * exp(cumsum(log(1+r))) pour rendements simples,
    mais ici on accepte rendements log OU simples :
    - si les rendements contiennent des valeurs très petites, les deux approx sont proches.
    - pour rester général, on fait : capital = capital_initial * (1+r).cumprod()

    Hypothèse : rendements simples. Si vous utilisez des log-returns, convertissez-les
    via exp(r) - 1 avant d'appeler cette fonction.
    """
    r = rendements_port.dropna()
    capital = capital_initial * (1.0 + r).cumprod()
    capital.name = "capital"
    return capital


def drawdown(courbe_capital: pd.Series) -> pd.Series:
    """
    Drawdown = (capital / max_capital_historique) - 1
    """
    c = courbe_capital.dropna()
    pic = c.cummax()
    dd = c / pic - 1.0
    dd.name = "drawdown"
    return dd


def max_drawdown(courbe_capital: pd.Series) -> float:
    """Renvoie le drawdown minimal (nombre négatif)."""
    dd = drawdown(courbe_capital)
    return float(dd.min())


@dataclass(frozen=True)
class Performance:
    """
    Petit conteneur pour afficher des métriques proprement.
    """
    rendement_annuel: float
    volatilite_annuelle: float
    sharpe: float
    max_drawdown: float


def performance(
    rendements_port: pd.Series,
    taux_sans_risque_annuel: float = 0.02,
    rendements_sont_log: bool = False,
) -> Performance:
    """
    Calcule des métriques annualisées :
    - Rendement annualisé (approx)
    - Volatilité annualisée
    - Sharpe annualisé
    - Max drawdown (sur la courbe de capitalisation)

    Paramètres
    ----------
    rendements_port : Series
        Rendements journaliers du portefeuille.
    taux_sans_risque_annuel : float
        Taux sans risque annualisé (ex: 0.02 = 2%).
    rendements_sont_log : bool
        Si True, on convertit log-returns -> rendements simples avant capitalisation.
    """
    r = rendements_port.dropna()

    if rendements_sont_log:
        r_simple = np.exp(r) - 1.0
    else:
        r_simple = r

    # Rendement moyen journalier -> annualisation (approx)
    mu_j = float(r_simple.mean())
    vol_j = float(r_simple.std(ddof=1))

    mu_a = (1.0 + mu_j) ** TRADING_DAYS_PER_YEAR - 1.0
    vol_a = vol_j * np.sqrt(TRADING_DAYS_PER_YEAR)

    # Sharpe : (E[R] - Rf) / vol
    rf_j = (1.0 + taux_sans_risque_annuel) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess_j = mu_j - rf_j
    sharpe = (excess_j / vol_j) * np.sqrt(TRADING_DAYS_PER_YEAR) if vol_j > 0 else np.nan

    capital = courbe_capitalisation(r_simple)
    mdd = max_drawdown(capital)

    return Performance(rendement_annuel=mu_a, volatilite_annuelle=vol_a, sharpe=float(sharpe), max_drawdown=float(mdd))


def covariance_annualisee(rendements: pd.DataFrame, rendements_sont_log: bool = False) -> pd.DataFrame:
    """
    Covariance annualisée des rendements.

    Note : si rendements sont des log-returns, la covariance annualisée est une approximation,
    mais c'est souvent acceptable pour une analyse exploratoire.
    """
    r = rendements.dropna()
    cov_j = r.cov()
    cov_a = cov_j * TRADING_DAYS_PER_YEAR
    return cov_a


def correlation(rendements: pd.DataFrame) -> pd.DataFrame:
    """Matrice de corrélation."""
    return rendements.dropna().corr()
