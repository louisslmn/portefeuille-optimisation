"""
visualisation.py
================

Fonctions de visualisation (Matplotlib) pour Streamlit.

On évite Plotly pour garder les dépendances légères.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def fig_prix(prix: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots()
    prix.plot(ax=ax, linewidth=1.2)
    ax.set_title("Historique des prix")
    ax.set_xlabel("Date")
    ax.set_ylabel("Prix (base 100)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def fig_courbe(capital: pd.Series, label: str = "Portefeuille") -> plt.Figure:
    fig, ax = plt.subplots()
    capital.plot(ax=ax, linewidth=2.0)
    ax.set_title(f"Courbe de capitalisation — {label}")
    ax.set_xlabel("Date")
    ax.set_ylabel("Capital (base 100)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def fig_drawdown(dd: pd.Series) -> plt.Figure:
    fig, ax = plt.subplots()
    dd.plot(ax=ax, linewidth=1.5)
    ax.set_title("Drawdown")
    ax.set_xlabel("Date")
    ax.set_ylabel("Drawdown")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def fig_corr(corr: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots()
    im = ax.imshow(corr.values, vmin=-1, vmax=1)
    ax.set_title("Matrice de corrélation")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.index)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.index)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def fig_poids(poids: pd.Series, titre: str = "Poids du portefeuille") -> plt.Figure:
    fig, ax = plt.subplots()
    poids.plot(kind="bar", ax=ax)
    ax.set_title(titre)
    ax.set_xlabel("Actifs")
    ax.set_ylabel("Poids")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def fig_poids_temps(poids_hist: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots()
    poids_hist.plot(ax=ax, linewidth=1.2)
    ax.set_title("Évolution des poids (dates de rebalancement)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Poids")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
