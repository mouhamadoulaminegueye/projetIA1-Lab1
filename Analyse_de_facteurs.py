import streamlit as st
import pandas as pd
import numpy as np
from matplotlib import pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr, shapiro

st.sidebar.title("California Housing Prices")
menu = st.sidebar.selectbox(
    "Navigation : ",
    ["Accueil", "Chargement des données", "Statistiques descriptives",
     "Visualisations", "Corrélations", "Rapport final"]
)

try:
    data = pd.read_csv('housing.csv')
except Exception as e:
    data = None
    st.write(e)

if menu == "Accueil":
    st.markdown(
        """
        <div style='text-align:center;'>
        <h1> Analyse des facteurs Influençant le prix des logements <h1/>
        <p style='color:blue'> Projet 1 - Statistiques descriptives </p>
        </div>
        """, unsafe_allow_html=True
    )

    st.write("""
    Cette application a pour objectif d'analyser le jeu de données **California Housing
    Prices**, qui détaille différentes caractéristiques des logements ainsi que leurs
    prix de vente en Californie.

    À travers une analyse statistique descriptive et des visualisations, nous allons :
    - Explorer les relations entre les caractéristiques des maisons et leur prix.
    - Identifier les caractéristiques les plus influentes sur le prix de vente.
    - Analyser les tendances du marché immobilier.
    """)

    st.write("Source des données : https://www.kaggle.com/datasets/camnugent/california-housing-prices")

    if data is not None:
        st.write(f"Le jeu de données contient {data.shape[0]} lignes et {data.shape[1]} colonnes.")
    else:
        st.write("Le fichier housing.csv est introuvable. Vérifiez qu'il se trouve dans le même dossier que ce script.")

elif menu == "Chargement des données":
    st.markdown("## Aperçu des données")

    if data is not None:
        st.write("Dimensions du jeu de données (lignes, colonnes) :")
        st.write(data.shape)

        st.write("Premières lignes :")
        st.write(data.head())

        st.write("Dernières lignes :")
        st.write(data.tail())

        st.write("Types des colonnes :")
        st.write(data.dtypes)

        st.write("Nombre de valeurs manquantes par colonne :")
        st.write(data.isnull().sum())

        st.write("Nombre total de valeurs manquantes :")
        st.write(data.isnull().sum().sum())
    else:
        st.write("Le fichier housing.csv est introuvable. Vérifiez qu'il se trouve dans le même dossier que ce script.")

elif menu == "Statistiques descriptives":
    st.markdown("## Statistiques descriptives")

    if data is not None:
        colonnes_num = data.select_dtypes(include=[np.number]).columns.tolist()

        st.write("Statistiques descriptives générales :")
        st.write(data.describe())

        st.write("Moyenne :")
        st.write(data[colonnes_num].mean())

        st.write("Médiane :")
        st.write(data[colonnes_num].median())

        st.write("Variance :")
        st.write(data[colonnes_num].var())

        st.write("Écart-type :")
        st.write(data[colonnes_num].std())

        st.markdown("### Distribution du prix des logements (median_house_value)")
        prix = data['median_house_value']
        st.write(f"Moyenne du prix : {prix.mean():.2f}")
        st.write(f"Médiane du prix : {prix.median():.2f}")
        st.write(f"Variance du prix : {prix.var():.2f}")
        st.write(f"Écart-type du prix : {prix.std():.2f}")

        if data['median_house_value'].shape[0] <= 5000:
            _, val = shapiro(prix)
            if val > 0.05:
                st.write("Les prix suivent une distribution Normale (test de Shapiro).")
            else:
                st.write("Les prix ne suivent pas une distribution Normale (test de Shapiro).")
    else:
        st.write("Le fichier housing.csv est introuvable. Vérifiez qu'il se trouve dans le même dossier que ce script.")

elif menu == "Visualisations":
    st.markdown("## Visualisations")

    if data is not None:
        colonnes_num = data.select_dtypes(include=[np.number]).columns.tolist()

        st.markdown("### Histogramme")
        colonne_hist = st.selectbox("Choisir une colonne : ", colonnes_num)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(data[colonne_hist].dropna(), bins=30, color='y', edgecolor='black')
        ax.set_xlabel(colonne_hist)
        ax.set_ylabel('Fréquences')
        ax.set_title(f'Histogramme de {colonne_hist}')
        st.pyplot(fig)

        st.markdown("### Boîte à moustache (Boxplot)")
        colonne_box = st.selectbox("Choisir une colonne pour le boxplot : ", colonnes_num)
        fig2, ax2 = plt.subplots(figsize=(8, 3))
        ax2.boxplot(data[colonne_box].dropna(), vert=False, patch_artist=True)
        ax2.set_title(f'Boîte à moustache de {colonne_box}')
        st.pyplot(fig2)

        st.markdown("### Prix moyen selon la proximité de l'océan")
        if 'ocean_proximity' in data.columns:
            moyenne_par_zone = data.groupby('ocean_proximity')['median_house_value'].mean()
            st.write(moyenne_par_zone)
            fig3, ax3 = plt.subplots(figsize=(8, 5))
            moyenne_par_zone.plot(kind='bar', ax=ax3, color='y', edgecolor='black')
            ax3.set_ylabel('Prix moyen')
            ax3.set_title('Prix moyen selon la proximité de l\'océan')
            st.pyplot(fig3)
    else:
        st.write("Le fichier housing.csv est introuvable. Vérifiez qu'il se trouve dans le même dossier que ce script.")

elif menu == "Corrélations":
    st.markdown("## Analyse des corrélations")

    if data is not None:
        colonnes_num = data.select_dtypes(include=[np.number]).columns.tolist()

        st.markdown("### Matrice de corrélation (Pearson)")
        corr = data[colonnes_num].corr(method='pearson')
        fig, ax = plt.subplots(figsize=(10, 10))
        sns.heatmap(corr, cmap='summer', annot=True, fmt='.2f', ax=ax)
        st.pyplot(fig)

        st.markdown("### Corrélation de chaque caractéristique avec le prix (median_house_value)")
        corr_prix = corr['median_house_value'].sort_values(ascending=False)
        st.write(corr_prix)

        st.markdown("### Corrélation détaillée entre deux variables")
        var1 = st.selectbox("Variable 1 : ", colonnes_num, index=colonnes_num.index('median_income') if 'median_income' in colonnes_num else 0)
        var2 = st.selectbox("Variable 2 : ", colonnes_num, index=colonnes_num.index('median_house_value') if 'median_house_value' in colonnes_num else 0)
        donnees_valides = data[[var1, var2]].dropna()
        coeff, _ = pearsonr(donnees_valides[var1], donnees_valides[var2])
        st.write(f"Le coefficient de corrélation de Pearson entre {var1} et {var2} est : {coeff:.3f}")
    else:
        st.write("Le fichier housing.csv est introuvable. Vérifiez qu'il se trouve dans le même dossier que ce script.")

else:
    st.markdown("## Rapport final")

    if data is not None:
        colonnes_num = data.select_dtypes(include=[np.number]).columns.tolist()
        corr = data[colonnes_num].corr(method='pearson')
        corr_prix = corr['median_house_value'].drop('median_house_value').sort_values(ascending=False)
        facteur_principal = corr_prix.index[0]
        facteur_negatif = corr_prix.index[-1]

        st.write(f"""
        L'analyse statistique descriptive et les corrélations réalisées sur le jeu de
        données California Housing Prices permettent de dégager les observations
        principales suivantes :

        - Le prix médian des logements (median_house_value) présente une moyenne de
          {data['median_house_value'].mean():.2f} et une médiane de
          {data['median_house_value'].median():.2f}, avec un écart-type de
          {data['median_house_value'].std():.2f}, ce qui indique une dispersion
          importante des prix selon les zones.

        - La caractéristique la plus corrélée positivement avec le prix est
          **{facteur_principal}** (corrélation de {corr_prix.iloc[0]:.2f}).

        - La caractéristique la plus corrélée négativement avec le prix est
          **{facteur_negatif}** (corrélation de {corr_prix.iloc[-1]:.2f}).
        """)

        st.markdown("### Recommandations pour les agences immobilières")
        st.write("""
        - Mettre en avant les caractéristiques les plus corrélées positivement avec le
          prix (par exemple le revenu médian du secteur) lors de l'évaluation des biens.
        - Adapter les stratégies commerciales selon la localisation géographique, la
          proximité de l'océan ayant un impact observable sur les prix moyens.
        - Prendre en compte la forte dispersion des prix (écart-type élevé) pour
          proposer des estimations différenciées selon les zones plutôt qu'un prix
          unique global.
        - Surveiller en priorité les variables les plus corrélées au prix afin
          d'anticiper les évolutions du marché immobilier.
        """)

        st.markdown("### Dépôt GitHub")
        st.write("Lien vers le dépôt GitHub contenant le code : https://github.com/votre-utilisateur/projet1-statistiques-descriptives")
    else:
        st.write("Le fichier housing.csv est introuvable. Vérifiez qu'il se trouve dans le même dossier que ce script.")
