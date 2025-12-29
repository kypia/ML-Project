import os
import pandas as pd
import matplotlib.pyplot as plt
import skimage
import skimage.io
import skimage.transform
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import GridSearchCV
import seaborn as sns # Pour un joli affichage (optionnel)

#%% Load dataset
df= pd.read_csv("./data/chinese_mnist.csv", low_memory = False)
print(df.head())

print("dataframe rows:", df.shape[0]) 
print("image files :", len(os.listdir("./data/images/")))

print('Chaque personne (suite_id) recopie 10 fois (sample_id) chaque nombre (code/value). Il y a 15 nombres differents (code), dont on donne la traduction (value).')
print('suite_id differents:', np.unique(df.suite_id))
print('nombres differents:', np.unique(df.value))

#%% Matchin image names
print('Pour chaque ligne du dataframe, il y a une image correspondante, dont le nom est : input_suite_id_sample_id_code')
def file_path_col(row):    
    file_path = f"input_{row['suite_id']}_{row['sample_id']}_{row['code']}.jpg" 
    return file_path

# Create file_path column
print('On ajoute les noms de fichier au dataframe')
df["file_path"] = df.apply(file_path_col, axis = 1)
df.head()

#%% Extract subset of data
start = 1
end = 31
print('On ne prend que les ', end-start, ' premieres personnes')

# Make training set
df_train = df.loc[(df['suite_id'] >= start) &  (df['suite_id'] < end),:]
X = []
y = []
for i in range(len(df_train)):
    image = skimage.io.imread('./data/images/' + df_train['file_path'].values[i])
    image = skimage.transform.resize(image, (64, 64, 1), mode='reflect')
    image = image.reshape(64*64)

    X.append(image)
    y.append(df_train['value'].values[i])

X = np.array(X)
y = np.array(y)
    
print('Size of the training set:', len(df_train))

#%% Visualisation
"""for i in range(1, len(df_train), 100):
    plt.figure()
    image = Image.open('./data/images/' + df_train['file_path'].values[i])
    plt.imshow(image)
    plt.title(df_train['value'].values[i])
    plt.axis('off')
    plt.show()"""

"""Pour l'instant on travaille sur 1500 images. On va prendre 80% pour le train 
et le restant pour le test pour que les calculs soient plus rapides. 
Une fois que tout sera correct, on repassera aux 15000 images"""

"""Si on regarde l'image de sklearn, le modèle qui correspondrait le mieux serait le SVM"""

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

while (True):
    acp = input("Activer l'ACP au préalable ? : (y/n)")
    if acp == 'y':
        pca = PCA(n_components=0.95, random_state=42)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)
        break
    elif acp == "n":
        break
    
models = {
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(kernel='rbf', C=10, gamma='scale', random_state=42), # C=10 marche souvent mieux pour MNIST
    "Neurones": MLPClassifier(hidden_layer_sizes=(256, 128), max_iter=500, random_state=42)
}

while(True):
    classificationChoisie = input("Entrer le nom du modèle de classification ! : \n" \
                                " (Random Forest, SVM, Neurones, caca pour quitter)\n")
    if classificationChoisie == "Random Forest":
        clf_rf = models["Random Forest"]
        clf_rf.fit(X_train, y_train)

        y_pred = clf_rf.predict(X_test)
        
    elif classificationChoisie == "SVM":
        #Plus efficace en effectuant l'ACP !
        clf_svm = models["SVM"]
        clf_svm.fit(X_train, y_train)

        y_pred = clf_svm.predict(X_test)

    elif classificationChoisie == "Neurones":
        #Plus efficace sans effectuer d'ACP !
        clf_mlp = models["Neurones"]
        clf_mlp.fit(X_train, y_train)
        
        y_pred = clf_mlp.predict(X_test)

    if classificationChoisie in ["Random Forest", "SVM", "Neurones"]:
        print(f"---------- Résultat modèle {classificationChoisie} ----------")
        score = accuracy_score(y_test, y_pred)
        print(score*100, ' %')
        
        # Afficher les détails par chiffre
        print("\nRapport détaillé :")
        print(classification_report(y_test, y_pred))
        """ precision   : quand le modèle prédit le bon caractère uniquement et à chaque fois que le caractère est là
            recall      : quand le modèle prédit correctement le caractère qu'il voit
            f1-score    : mélange des deux"""

        # (Optionnel) Matrice de confusion simplifiée
        print("Matrice de confusion :")
        print(confusion_matrix(y_test, y_pred))

    elif classificationChoisie == "caca": break

    else:
        # Définition de la grille à explorer
        print("------- Test param -------")
        param_grid = {
            'hidden_layer_sizes': [(128,), (256,), (128, 64), (256, 128)],
            'activation': ['relu', 'tanh'],
            'learning_rate_init': [0.001, 0.01],
            'solver' : ['adam', 'sgd', 'lbfgs']
        }

        print("Recherche des meilleurs paramètres pour le MLP (GridSearch)...")
        mlp = MLPClassifier(max_iter=500, random_state=42)
        clf = GridSearchCV(mlp, param_grid, cv=3, verbose=2, n_jobs=-1) # n_jobs=-1 utilise tous tes coeurs CPU

        clf.fit(X_train, y_train)

        print("Meilleurs paramètres trouvés :", clf.best_params_)
        print("Meilleur score :", clf.best_score_)