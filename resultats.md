# Pour 10 presonnes
## Avec ACP (scaling)
Random Forest   - 56%
SVM             - 55%
Neurones        - 52,33%
## Avec kPCA
Random Forest   - 60,67% (45 composantes)
SVM             - 62,33% (45 composantes)
Neurones        - 69,33% (53 composantes)
## Sans ACP
Random Forest   - 51%
SVM             - 57,33%
Neurones        - 54%
# Pour 50 personnes
## Avec ACP (scaling)
Random Forest   - 67,93%
SVM             - 68,47%
Neurones        - 68,53%
## Avec kPCA
Random Forest   - 74,13% (45 composantes)
SVM             - 83,87% (45 composantes)
Neurones        - 85,33% (45 composantes)
## Sans ACP
Random Forest   - 63,33%
SVM             - 76,80%
Neurones        - 72,73%
# Pour 100 personnes
## Avec ACP (scaling)
Random Forest   - 66,43%
SVM             - 66,37%
Neurones        - 72,27%
## Avec kPCA
Random Forest   - 74,27% (45 composantes)
SVM             - 81,97% (45 composantes)
Neurones        - 84,53% (55 composantes)
Voting          - 85,07% (Random Forest + SVM + Neurones / weights=[1, 1.75, 2])
Voting          - 86,33% (Random Forest + SVM + Neurones / weights=[0.5, 2.5, 1.5] / 55 composantes)
## Sans ACP
Random Forest   - 61,63%
SVM             - 79,13%
Neurones        - 77,23%