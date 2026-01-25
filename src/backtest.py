"""
backtest.py
===========

Backtest très simple, mais suffisant pour démontrer :
- estimation rolling (fenêtre de lookback)
- rebalancement périodique
- comparaison de stratégies (equal-weight / risk parity / max sharpe / min variance)
- calcul de performance out-of-sample

Important :
- Ce n'est pas un framework "institutionnel".
- Le but est d'être lisible et correct, tout en restant léger.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Literal, Tuple

import numpy as np
import pandas as pd

from portefeuille import calculer_rendements, rendement_portefeuille, courbe_capitalisation
from portefeuille import TRADING_DAYS_PER_YEAR
from optimisation import risk_parity, max_sharpe_random_search, min_variance_pratique


Strategie = Literal["equal_weight", "risk_parity", "max_sharpe", "min_variance"]


@dataclass(frozen=True)
class BacktestConfig:
    strategie: Strategie = "risk_parity"
    lookback_jours: int = 252
    rebalance: str = "M"  # "M" (mensuel), "W" (hebdo), "Q" (trimestriel)
    taux_sans_risque_annuel: float = 0.02
    n_portefeuilles_mc: int = 15_000
    max_poids: float = 0.60
    seed: int = 0


def _poids_strategie(
    r_lookback: pd.DataFrame,
    cfg: BacktestConfig,
) -> np.ndarray:
    """
    Calcule les poids à une date de rebalancement en utilisant uniquement
    les rendements historiques sur la fenêtre de lookback.
    """
    n = r_lookback.shape[1]
    cov = (r_lookback.cov() * TRADING_DAYS_PER_YEAR).to_numpy()

    if cfg.strategie == "equal_weight":
        return np.ones(n) / n

    if cfg.strategie == "risk_parity":
        return risk_parity(cov)

    if cfg.strategie == "min_variance":
        return min_variance_pratique(cov)

    if cfg.strategie == "max_sharpe":
        mu = (r_lookback.mean() * TRADING_DAYS_PER_YEAR).to_numpy()
        w, _ = max_sharpe_random_search(
            mu=mu,
            cov=cov,
            taux_sans_risque_annuel=cfg.taux_sans_risque_annuel,
            n_portefeuilles=cfg.n_portefeuilles_mc,
            max_poids=cfg.max_poids,
            seed=cfg.seed,
        )
        return w

    raise ValueError(f"Stratégie inconnue : {cfg.strategie}")


def run_backtest(prix: pd.DataFrame, cfg: BacktestConfig) -> Dict[str, object]:
    """
    Lance le backtest.

    Retour :
    - "rendements_portefeuille" : Series de rendements journaliers out-of-sample
    - "poids" : DataFrame des poids à chaque date de rebalancement
    - "dates_rebal" : DatetimeIndex
    """
    # Rendements simples pour la capitalisation (plus intuitif en démo)
    r = calculer_rendements(prix, methode="simple").dropna()

    # dates de rebalancement
    dates_rebal = r.resample(cfg.rebalance).last().index

    poids_hist = []
    rend_port = []

    # On fait un backtest "walk-forward"
    for d in dates_rebal:
        # lookback window
        debut = d - pd.tseries.offsets.BDay(cfg.lookback_jours)
        r_look = r.loc[debut:d].dropna()
        if len(r_look) < max(30, int(cfg.lookback_jours * 0.5)):
            # pas assez d'historique
            continue

        w = _poids_strategie(r_look, cfg)
        poids_hist.append(pd.Series(w, index=prix.columns, name=d))

        # période out-of-sample : du lendemain jusqu'au prochain rebal (exclu)
        idx = dates_rebal.get_loc(d)
        d_suiv = dates_rebal[idx + 1] if idx + 1 < len(dates_rebal) else r.index[-1]
        r_oos = r.loc[d:d_suiv].iloc[1:]  # on évite de "tricher" en incluant le jour du rebal
        if len(r_oos) == 0:
            continue

        rp = rendement_portefeuille(r_oos, w)
        rend_port.append(rp)

    if len(rend_port) == 0:
        raise RuntimeError("Backtest impossible (pas assez de données).")

    rend_portefeuille = pd.concat(rend_port).sort_index()
    df_poids = pd.concat(poids_hist, axis=1).T.sort_index()

    return {
        "rendements_portefeuille": rend_portefeuille,
        "poids": df_poids,
        "dates_rebal": df_poids.index,
        "rendements_actifs": r,
    }
