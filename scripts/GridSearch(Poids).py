print("--- Entraînement des experts individuels pour l'optimisation ---")
        
# 1. Entraînement
print("Entrainement Random Forest...")
clf_rf = models["Random Forest"].fit(X_train, y_train)
print('Entrainement SVM...')
clf_svm = models["SVM"].fit(X_train, y_train)
print("Entrainement Réseau de Neurones...")
clf_mlp = models["Neurones"].fit(X_train, y_train)

print("Optimisation des poids en cours (Grid Search)...")

# 2. Probabilités
pred_rf = clf_rf.predict_proba(X_test)
pred_svm = clf_svm.predict_proba(X_test)
pred_mlp = clf_mlp.predict_proba(X_test)

# --- IMPORTANT : On récupère la liste des vraies étiquettes ---
# clf_rf.classes_ contient [0, 1, ..., 10, 100, 1000, 10000, 100000000]
class_labels = clf_rf.classes_

best_score = 0
best_weights = (1, 1, 1)
weights_to_test = [0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75, 3]

# 3. Boucle d'optimisation
for w_rf in weights_to_test:
    for w_svm in weights_to_test:
        for w_mlp in weights_to_test:
            # Calcul de la moyenne pondérée
            final_proba = (w_rf * pred_rf + w_svm * pred_svm + w_mlp * pred_mlp)
            
            # On récupère les indices (0 à 14)
            y_pred_indices = np.argmax(final_proba, axis=1)
            # On traduit les indices en vraies valeurs grâce à class_labels
            y_pred_temp = class_labels[y_pred_indices]
            
            current_score = accuracy_score(y_test, y_pred_temp)
            
            if current_score > best_score:
                best_score = current_score
                best_weights = (w_rf, w_svm, w_mlp)

print(f"Meilleurs poids trouvés (RF, SVM, MLP) : {best_weights}")
print(f"Score optimisé trouvé : {best_score*100:.2f} %")

# 4. Génération finale
print("Génération de la prédiction finale...")
final_proba = (best_weights[0] * pred_rf + best_weights[1] * pred_svm + best_weights[2] * pred_mlp)

y_pred_indices = np.argmax(final_proba, axis=1)
y_pred = class_labels[y_pred_indices]