import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# On ajoute le dossier src/ au PYTHONPATH pour pouvoir importer nos modules
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

from portefeuille import (
    charger_prix_csv,
    calculer_rendements,
    rendement_portefeuille,
    courbe_capitalisation,
    drawdown,
    performance,
    covariance_annualisee,
    correlation,
    TRADING_DAYS_PER_YEAR,
)
from optimisation import normaliser_simplexe, risk_parity, max_sharpe_random_search, min_variance_pratique
from backtest import BacktestConfig, run_backtest
from visualisation import fig_prix, fig_courbe, fig_drawdown, fig_corr, fig_poids, fig_poids_temps


st.set_page_config(
    page_title="Portefeuille",
    page_icon="📈",
    layout="wide",
)

st.title("Tableau de bord de portefeuille & optimisation simple")
st.caption(
    "Objectif : Cette application permet d’analyser un ensemble d’actifs à partir d’un historique de prix "
)

# ----------------------------
# Chargement des données
# ----------------------------

@st.cache_data
def load_data() -> pd.DataFrame:
    path = ROOT / "data" / "prix_synthetiques.csv"
    return charger_prix_csv(str(path))


prix = load_data()
actifs = list(prix.columns)

with st.expander("À propos des données (données d’exemple)", expanded=False):
    st.markdown(
        """
Les prix fournis sont synthétiques mais réalistes (corrélations, volatilités, tendances).
L’idée est de pouvoir tester l’outil sans internet (pas de dépendance à une API).

Vous pouvez remplacer le fichier `data/prix_synthetiques.csv` par vos propres données
(si vous respectez le même format : colonne `date` + une colonne par actif).
        """
    )

# ----------------------------
# Sidebar : paramètres
# ----------------------------
st.sidebar.header("Paramètres")
selection_actifs = st.sidebar.multiselect("Actifs à inclure", actifs, default=actifs[:5])
if len(selection_actifs) < 2:
    st.sidebar.warning("Sélectionnez au moins 2 actifs.")

start = st.sidebar.date_input("Date de début", value=prix.index.min().date())
end = st.sidebar.date_input("Date de fin", value=prix.index.max().date())

taux_rf = st.sidebar.slider("Taux sans risque (annuel)", 0.0, 0.10, 0.02, 0.005)

mode = st.sidebar.radio(
    "Mode",
    ["Analyse statique (poids à une date)", "Backtest (rebalancement)"],
)

# Filtrage des prix
prix_sel = prix.loc[pd.to_datetime(start) : pd.to_datetime(end), selection_actifs].dropna()

if prix_sel.empty:
    st.error("Plage de dates invalide : aucune donnée disponible.")
    st.stop()

# Rendements simples (intuitifs pour capitalisation)
r_simple = calculer_rendements(prix_sel, methode="simple").dropna()

# ----------------------------
# Fonctions utilitaires UI
# ----------------------------

def format_pct(x: float) -> str:
    return f"{100*x:,.2f} %"


# ----------------------------
# UI : onglets principaux
# ----------------------------
tab1, tab2, tab3 = st.tabs(["Analyse", "Explications", "Téléchargements"])


# ============================
# TAB 1 — Analyse
# ============================
with tab1:
    colA, colB = st.columns([1.1, 0.9], gap="large")

    with colA:
        st.subheader("Données & contexte")
        st.pyplot(fig_prix(prix_sel))

        corr = correlation(r_simple)
        st.pyplot(fig_corr(corr))

    with colB:
        st.subheader("Construction du portefeuille")

        if mode.startswith("Analyse statique"):
            st.markdown("Choisissez des **poids** (long‑only) ou utilisez une **optimisation simple**.")

            choix = st.radio("Méthode", ["Poids manuels", "Optimiser (Risk Parity / Max Sharpe / Min Variance)"])

            if choix == "Poids manuels":
                st.caption("Les sliders ci‑dessous sont normalisés automatiquement pour que la somme = 100%.")

                w = []
                for a in selection_actifs:
                    w.append(st.slider(f"Poids — {a}", 0.0, 1.0, 1.0/len(selection_actifs), 0.01))
                w = normaliser_simplexe(np.array(w))

                poids = pd.Series(w, index=selection_actifs, name="poids")

            else:
                opt = st.selectbox("Stratégie", ["Risk Parity", "Max Sharpe (Monte Carlo)", "Min Variance (pratique)"])
                cov = covariance_annualisee(r_simple).to_numpy()
                mu = (r_simple.mean() * TRADING_DAYS_PER_YEAR).to_numpy()

                if opt == "Risk Parity":
                    w = risk_parity(cov)
                    poids = pd.Series(w, index=selection_actifs, name="poids")

                elif opt == "Min Variance (pratique)":
                    w = min_variance_pratique(cov)
                    poids = pd.Series(w, index=selection_actifs, name="poids")

                else:
                    n_mc = st.slider("Nombre de portefeuilles testés (Monte Carlo)", 1_000, 80_000, 20_000, 1_000)
                    max_poids = st.slider("Poids max par actif", 0.10, 1.00, 0.60, 0.05)
                    w, best_sh = max_sharpe_random_search(
                        mu=mu,
                        cov=cov,
                        taux_sans_risque_annuel=taux_rf,
                        n_portefeuilles=n_mc,
                        max_poids=max_poids,
                        seed=42,
                    )
                    poids = pd.Series(w, index=selection_actifs, name="poids")
                    st.info(f"Meilleur Sharpe trouvé (approx.) : **{best_sh:.2f}**")

            st.pyplot(fig_poids(poids))

            # Calcul performance
            r_port = rendement_portefeuille(r_simple, poids.to_numpy())
            capital = courbe_capitalisation(r_port, capital_initial=100.0)
            dd = drawdown(capital)
            perf = performance(r_port, taux_sans_risque_annuel=taux_rf, rendements_sont_log=False)

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rendement annualisé", format_pct(perf.rendement_annuel))
            c2.metric("Volatilité annualisée", format_pct(perf.volatilite_annuelle))
            c3.metric("Sharpe", f"{perf.sharpe:.2f}")
            c4.metric("Max drawdown", format_pct(perf.max_drawdown))

            st.pyplot(fig_courbe(capital))
            st.pyplot(fig_drawdown(dd))

            st.caption("Astuce : changez la période (sidebar) et observez comment les corrélations / métriques évoluent.")

        else:
            st.markdown("Backtest walk‑forward : on ré‑optimise périodiquement sur une fenêtre glissante, puis on applique les poids out‑of‑sample.")

            strategie = st.selectbox(
                "Stratégie",
                ["equal_weight", "risk_parity", "max_sharpe", "min_variance"],
                format_func=lambda s: {
                    "equal_weight": "Equal‑weight (benchmark)",
                    "risk_parity": "Risk Parity",
                    "max_sharpe": "Max Sharpe (Monte Carlo)",
                    "min_variance": "Min Variance (pratique)",
                }[s],
            )

            lookback = st.slider("Lookback (jours bourse)", 60, 756, 252, 21)
            reb = st.selectbox("Fréquence de rebalancement (W=Hebdomadaire, M=Mensuel, Q=Trimestriel)", ["W", "M", "Q"], index=1)
            max_poids = st.slider("Poids max par actif (pour Max Sharpe)", 0.10, 1.00, 0.60, 0.05)
            n_mc = st.slider("Nombre de portefeuilles testés (Max Sharpe)", 1_000, 80_000, 15_000, 1_000)

            cfg = BacktestConfig(
                strategie=strategie,
                lookback_jours=lookback,
                rebalance=reb,
                taux_sans_risque_annuel=taux_rf,
                n_portefeuilles_mc=n_mc,
                max_poids=max_poids,
                seed=42,
            )

            if st.button("▶️ Lancer le backtest", type="primary"):
                res = run_backtest(prix_sel, cfg)
                r_port = res["rendements_portefeuille"]
                capital = courbe_capitalisation(r_port, 100.0)
                dd = drawdown(capital)
                perf = performance(r_port, taux_sans_risque_annuel=taux_rf, rendements_sont_log=False)

                c1, c2, c3, c4 = st.columns(4)
                c1.metric("Rendement annualisé", format_pct(perf.rendement_annuel))
                c2.metric("Volatilité annualisée", format_pct(perf.volatilite_annuelle))
                c3.metric("Sharpe", f"{perf.sharpe:.2f}")
                c4.metric("Max drawdown", format_pct(perf.max_drawdown))

                st.pyplot(fig_courbe(capital, label="Backtest"))
                st.pyplot(fig_drawdown(dd))

                st.subheader("Poids au fil du temps")
                st.pyplot(fig_poids_temps(res["poids"]))

                st.dataframe(res["poids"].round(3), use_container_width=True)


# ============================
# TAB 2 — Explications
# ============================
with tab2:
    st.subheader("Pourquoi ces choix ? (notes de méthode)")

    st.markdown(
        """
### 1) Rendements : simples vs log
- Rendement simple : \\( r_t = \\frac{P_t}{P_{t-1}} - 1 \\)  
  → pratique pour faire \\( (1+r) \\) et une capitalisation intuitive.
- Log‑return : \\( \\ln(P_t) - \\ln(P_{t-1}) \\)  
  → très utilisé en finance quant car il s'additionne dans le temps.

Ici, on utilise surtout les rendements simples pour rester intuitif en interface.
        """
    )

    st.markdown(
        """
### 2) Risk Parity (idée)
On veut répartir le risque : chaque actif contribue autant à la volatilité du portefeuille.

- Variance portefeuille : \\( \\sigma_p^2 = w^\\top \\Sigma w \\)
- Contribution au risque d'un actif : \\( RC_i = \\frac{w_i (\\Sigma w)_i}{w^\\top \\Sigma w} \\)

En Risk Parity, on cherche \\( RC_i \\approx 1/N \\).

On implémente une itération multiplicative simple (lisible, sans solveur externe).
        """
    )

    st.markdown(
        """
### 3) “Max Sharpe” sans solveur lourd
Un solveur exact (QP / contraintes long‑only) ajoute des dépendances.

Ici on utilise une approche très simple :
1. générer beaucoup de portefeuilles aléatoires (poids long‑only)
2. calculer le Sharpe de chacun
3. garder le meilleur

Ce n'est pas exact à 100%, mais c'est robuste et compréhensible.
        """
    )

    st.markdown(
        """
### 4) Backtest walk‑forward
On évite le “look‑ahead bias” :
- à chaque date de rebalancement, on estime (mu, cov) uniquement avec le passé
- on applique ensuite les poids sur la période suivante

C'est une structure classique pour tester une stratégie.
        """
    )

# ============================
# TAB 3 — Téléchargements
# ============================
with tab3:
    st.subheader("Exporter des résultats")

    # Poids manuels : on essaye de reconstruire une table si possible
    st.markdown("Selon le mode, vous pouvez exporter les poids / performances (utile pour un rapport).")

    # Export des données brutes filtrées
    csv_prix = prix_sel.to_csv(index=True).encode("utf-8")
    st.download_button(
        "⬇️ Télécharger les prix filtrés (CSV)",
        data=csv_prix,
        file_name="prix_filtrés.csv",
        mime="text/csv",
    )

    csv_r = r_simple.to_csv(index=True).encode("utf-8")
    st.download_button(
        "⬇️ Télécharger les rendements (CSV)",
        data=csv_r,
        file_name="rendements.csv",
        mime="text/csv",
    )
