from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier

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