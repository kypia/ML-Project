# Projet de Machine Learning
Implémentations de plusieurs méthodes de classification supervisée sur le jeu de données chinese MNIST afin de reconnaître des caractères mandarins manuscrits. Détermination de la méthode la plus appropriée selon différents indicateurs de performance.

---

## ⚙️ Configuration et Installation (Conda)

Ce projet utilise un environnement Conda pour garantir la reproductibilité. 

1.  **Cloner le Dépôt :**
    ```bash
    git clone [https://github.com/votre_nom/ML-Project.git](https://github.com/votre_nom/ML-Project.git)
    cd ML-Project
    ```

2.  **Créer et Activer l'Environnement :**
    L'environnement sera créé à partir du fichier `environment.yml` inclus.
    ```bash
    conda env create -f environment.yml
    conda activate DataScience  # (ou le nom spécifié dans le fichier .yml)
    ```
    *Si vous utilisez Spyder*, il doit être lancé depuis cet environnement.

**NB** : Utilisez cet environnement pour tout ce qui touche au cours, projets et TP de **DataScience** (Analyse de données, Machine Learning et Signal Processing). Il est là pour ça et cooked aux petits oignons.

---

## 💾 Accès aux Données (Chinese MNIST)

Les données brutes ne sont pas **stockées** dans ce dépôt en raison de leur taille.
Veuillez les télécharger à partir du lien OneDrive suivant et les placer dans le dossier local `data/`.

1.  **Lien OneDrive :** [Télécharger les données JPG Chinese MNIST (61 Mo)](<https://alumniumonsac-my.sharepoint.com/:u:/r/personal/242219_umons_ac_be/Documents/images.zip?csf=1&web=1&e=WlcJoT>)

2.  **Placez le dossier téléchargé** (assurez-vous qu'il contient tous les fichiers JPG) dans le chemin local **`data/`**.

Le code Python du projet attend ces fichiers à cet emplacement pour pouvoir s'exécuter.

---

## 📂 Structure du Projet

* `data/images/`: Images JPG (fichiers locaux, ignorés par Git).
* `data/chinese_mnist.csv`: Fichier CSV léger (suivi par Git).
* `docs`: PDF des consignes.
* `scripts/`: Scripts Python donnés par le prof + certainement d'autres au fur et à mesure.
* `notebooks/`: Notebooks Jupyter pour l'analyse exploratoire et les tests rapides.
* `environment.yml`: Recette de l'environnement Conda.
