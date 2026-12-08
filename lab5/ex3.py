import numpy as np
from numpy.ma.core import count
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from tensorflow import keras

#1
data = loadmat('./shuttle.mat')
X, y = data['X'], data['y'].ravel()

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.5)
contamination_rate = count([val for val in y if val==1]) / len(y)
print(contamination_rate)

X_min = np.min(X_train, axis=0)
X_max = np.max(X_train, axis=0)
X_train = (X_train - X_min) / (X_max - X_min)
X_test = (X_test - X_min) / (X_max - X_min)


#2
class Autoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential([
            keras.layers.Dense(8, activation='relu'),
            keras.layers.Dense(5, activation='relu'),
            keras.layers.Dense(3, activation='relu')
        ])
        self.decoder = keras.Sequential([
            keras.layers.Dense(5, activation='relu'),
            keras.layers.Dense(8, activation='relu'),
            keras.layers.Dense(9, activation='sigmoid')
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))


#3
model = Autoencoder()
model.compile(optimizer='adam', loss='mse')
history = model.fit(X_train, X_train, epochs=100, batch_size=1024, validation_data=(X_test, X_test))

plt.figure()
plt.plot(history.history['loss'], label='train')
plt.plot(history.history['val_loss'], label='validation')
plt.legend()
plt.show()

#4
rec_train = model.predict(X_train)
rec_test = model.predict(X_test)

scores_train = np.mean((X_train - rec_train) ** 2, axis=1)
scores_test = np.mean((X_test - rec_test) ** 2, axis=1)
threshold = np.quantile(scores_train, 1 - contamination_rate)

pred_train = scores_train > threshold
pred_test = scores_test > threshold

ba_train = balanced_accuracy_score(y_train, pred_train)
ba_test = balanced_accuracy_score(y_test, pred_test)
print(f'for autoencoder: ba train = {ba_train}\nba test = {ba_test}')
