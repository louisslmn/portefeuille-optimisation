"""
optimisation.py
===============

Optimisations simples mais utiles pour un portfolio long-only (poids >= 0, somme=1).

Pourquoi "simple" ?
- On évite volontairement des dépendances lourdes (ex: solveurs de QP).
- On propose des méthodes faciles à comprendre et robustes.

Méthodes disponibles :
- Risk Parity (égalisation des contributions au risque)
- Max Sharpe par recherche aléatoire contrôlée (Monte Carlo sur les poids)
- Min-variance "pratique" (solution analytique puis projection long-only)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


def normaliser_simplexe(poids: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Projection "simple" sur le simplexe des poids long-only (poids >= 0, somme = 1).

    - On coupe les négatifs à 0
    - On renormalise

    Ce n'est pas une projection au sens optimisation convexe, mais c'est
    une approche très pratique quand on veut une solution simple et robuste.
    """
    w = np.asarray(poids, dtype=float).copy()
    w[w < 0] = 0.0
    s = float(w.sum())
    if s < eps:
        # Si tout est à 0, on renvoie un equal-weight par sécurité
        return np.ones_like(w) / len(w)
    return w / s


def _portfolio_vol(cov: np.ndarray, w: np.ndarray) -> float:
    return float(np.sqrt(w.T @ cov @ w))


def risk_parity(cov: np.ndarray, max_iter: int = 10_000, tol: float = 1e-8) -> np.ndarray:
    """
    Calcule des poids Risk Parity via une itération multiplicative.

    Idée :
    - contribution_risque_i = w_i * (Sigma w)_i / (w' Sigma w)
    - en Risk Parity : contributions égales (~ 1/N)

    On met à jour w en réduisant les actifs qui contribuent trop au risque.
    """
    n = cov.shape[0]
    w = np.ones(n) / n

    for _ in range(max_iter):
        port_var = float(w.T @ cov @ w)
        if port_var <= 0:
            return np.ones(n) / n

        mrc = cov @ w  # marginal risk contribution (non normalisé)
        rc = w * mrc / port_var  # risk contribution (normalisé)
        cible = np.ones(n) / n

        err = np.max(np.abs(rc - cible))
        if err < tol:
            break

        # Update multiplicatif : si rc_i trop grand -> w_i diminue
        w = w * (cible / np.maximum(rc, 1e-12))
        w = normaliser_simplexe(w)

    return w


def max_sharpe_random_search(
    mu: np.ndarray,
    cov: np.ndarray,
    taux_sans_risque_annuel: float = 0.02,
    n_portefeuilles: int = 20_000,
    max_poids: float = 0.60,
    seed: int = 0,
) -> Tuple[np.ndarray, float]:
    """
    Approximation d'un portefeuille "Max Sharpe" par recherche aléatoire.

    Principe :
    - On génère des vecteurs de poids long-only sur le simplexe (Dirichlet)
    - On filtre ceux qui dépassent max_poids
    - On calcule Sharpe et on conserve le meilleur

    Avantage : zéro dépendance lourde, très robuste, facile à expliquer.
    Inconvénient : pas un solveur exact (mais suffisant ici).
    """
    rng = np.random.default_rng(seed)
    n = len(mu)

    rf = taux_sans_risque_annuel
    best_w = np.ones(n) / n
    best_sharpe = -np.inf

    for _ in range(n_portefeuilles):
        w = rng.dirichlet(alpha=np.ones(n))
        if max_poids is not None and np.max(w) > max_poids:
            continue

        ret = float(w @ mu)
        vol = _portfolio_vol(cov, w)
        sharpe = (ret - rf) / vol if vol > 0 else -np.inf

        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_w = w

    return best_w, float(best_sharpe)


def min_variance_pratique(cov: np.ndarray) -> np.ndarray:
    """
    Minimum variance "pratique" :
    - solution analytique non contrainte : w* ∝ Σ^{-1} 1
    - puis projection simple long-only (couper négatifs, renormaliser)

    Cette méthode est utile car elle montre une idée standard (Markowitz),
    tout en restant légère en dépendances.
    """
    n = cov.shape[0]
    ones = np.ones(n)

    # petite régularisation pour éviter une matrice quasi-singulière
    cov_reg = cov + 1e-8 * np.eye(n)

    inv = np.linalg.inv(cov_reg)
    w = inv @ ones
    w = w / float(ones.T @ inv @ ones)

    return normaliser_simplexe(w)
