import numpy as np
from numpy.ma.core import count
import matplotlib.pyplot as plt
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from pyod.utils.data import generate_data
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.svm import OneClassSVM
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from pyod.utils.utility import standardizer



#1
data = np.random.multivariate_normal([5, 10, 2], [[3, 2, 2], [2, 10, 1], [2, 1, 2]], size=500)

plt.figure()
plt.axes(projection='3d')
plt.scatter(data[:, 0], data[:, 1], zs=data[:, 2], s=20)
plt.show()

miu = np.mean(data, axis=0)

X = data - miu
sigma = X.T @ X / len(X)
delta, P = np.linalg.eigh(sigma)

delta = np.sort(delta)[::-1]
P = P[:, ::-1]

cumulative = np.cumsum(delta)

#2
plt.figure()
plt.bar([1, 2, 3], delta)
plt.step([1, 2, 3], cumulative, where='mid')
plt.show()

#3
X_prim = X @ P

z_score = np.abs(X_prim[:, 2] - np.mean(X_prim[:, 2]))
threshold = np.quantile(z_score, 0.9)
anomalies = (z_score > threshold)

x_in = data[anomalies == False]
x_out = data[anomalies == True]

plt.figure()
plt.axes(projection='3d')
plt.scatter(x_in[:, 0], x_in[:, 1], zs=x_in[:, 2], s=20, c="tab:blue")
plt.scatter(x_out[:, 0], x_out[:, 1], zs=x_out[:, 2], s=20, c="tab:red")
plt.show()

z_score = np.abs(X_prim[:, 1] - np.mean(X_prim[:, 1]))
threshold = np.quantile(z_score, 0.9)
anomalies = (z_score > threshold)

x_in = data[anomalies == False]
x_out = data[anomalies == True]

plt.figure()
plt.axes(projection='3d')
plt.scatter(x_in[:, 0], x_in[:, 1], zs=x_in[:, 2], s=20, c="tab:blue")
plt.scatter(x_out[:, 0], x_out[:, 1], zs=x_out[:, 2], s=20, c="tab:red")
plt.show()

#4
X_prim = X @ P
X_prim = X_prim / np.sqrt(delta)

z_score = np.sum((X_prim - np.mean(X_prim, axis=0)) ** 2, axis=1)
threshold = np.quantile(z_score, 0.9)
anomalies = (z_score > threshold)

x_in = data[anomalies == False]
x_out = data[anomalies == True]

plt.figure()
plt.axes(projection='3d')
plt.scatter(x_in[:, 0], x_in[:, 1], zs=x_in[:, 2], s=20, c="tab:blue")
plt.scatter(x_out[:, 0], x_out[:, 1], zs=x_out[:, 2], s=20, c="tab:red")
plt.show()
