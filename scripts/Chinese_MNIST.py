import os
import pandas as pd
import matplotlib.pyplot as plt
import skimage
import skimage.io
import skimage.transform
import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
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
end = 11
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

