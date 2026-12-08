import numpy as np
from numpy.ma.core import count
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from pyod.utils.utility import standardizer
from pyod.models.pca import PCA
from pyod.models.kpca import KPCA
from sklearn.metrics import balanced_accuracy_score

#1
data = loadmat('./shuttle.mat')
X, y = data['X'], data['y'].ravel()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.6)
contamination_rate = count([val for val in y_train if val==1]) / len(y_train)
print(contamination_rate)

X_train, X_test = standardizer(X_train, X_test)

model_pca = PCA(contamination=contamination_rate)
model_pca.fit(X_train)

delta = model_pca.explained_variance_
cumulative = np.cumsum(delta)

plt.figure()
plt.bar(range(1, len(delta) + 1), delta)
plt.step(range(1, len(delta) + 1), cumulative, where='mid')
plt.show()

#2
pred_train = model_pca.labels_
pred_test = model_pca.predict(X_test)

ba_train = balanced_accuracy_score(y_train, pred_train)
ba_test = balanced_accuracy_score(y_test, pred_test)
print(f'for pca: ba train = {ba_train}\nba test = {ba_test}')

model_kpca = KPCA(contamination=contamination_rate, n_components=X_train.shape[1])
model_kpca.fit(X_train)

pred_train = model_kpca.labels_
pred_test = model_kpca.predict(X_test)

ba_train = balanced_accuracy_score(y_train, pred_train)
ba_test = balanced_accuracy_score(y_test, pred_test)
print(f'for kpca: ba train = {ba_train}\nba test = {ba_test}')
