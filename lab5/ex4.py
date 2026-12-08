import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import accuracy_score

#1
(X_train, y_train), (X_test, y_test) = tf.keras.datasets.mnist.load_data()
X_train = X_train.astype('float32') / 255
X_test = X_test.astype('float32') / 255
X_train = X_train[..., np.newaxis]
X_test = X_test[..., np.newaxis]

X_train_noisy = tf.clip_by_value(X_train + 0.35 * tf.random.normal(X_train.shape), 0, 1).numpy()
X_test_noisy = tf.clip_by_value(X_test + 0.35 * tf.random.normal(X_test.shape), 0, 1).numpy()


#2
class ConvAutoencoder(keras.Model):
    def __init__(self):
        super().__init__()
        self.encoder = keras.Sequential([
            keras.layers.Conv2D(8, (3, 3), activation='relu', strides=2, padding='same'),
            keras.layers.Conv2D(4, (3, 3), activation='relu', strides=2, padding='same')
        ])
        self.decoder = keras.Sequential([
            keras.layers.Conv2DTranspose(4, (3, 3), activation='relu', strides=2, padding='same'),
            keras.layers.Conv2DTranspose(8, (3, 3), activation='relu', strides=2, padding='same'),
            keras.layers.Conv2D(1, (3, 3), activation='sigmoid', padding='same')
        ])

    def call(self, x):
        return self.decoder(self.encoder(x))


#3
model = ConvAutoencoder()
model.compile(optimizer='adam', loss='mse')
model.fit(X_train, X_train, epochs=10, batch_size=64, validation_data=(X_test, X_test))

rec_train = model.predict(X_train)
scores_train = np.mean((X_train - rec_train) ** 2, axis=(1, 2, 3))
threshold = np.mean(scores_train) + np.std(scores_train)

rec_test = model.predict(X_test)
rec_test_noisy = model.predict(X_test_noisy)
scores_test = np.mean((X_test - rec_test) ** 2, axis=(1, 2, 3))
scores_test_noisy = np.mean((X_test_noisy - rec_test_noisy) ** 2, axis=(1, 2, 3))

pred_test = scores_test > threshold
pred_test_noisy = scores_test_noisy > threshold

acc_test = accuracy_score(np.zeros(len(X_test)), pred_test)
acc_test_noisy = accuracy_score(np.ones(len(X_test_noisy)), pred_test_noisy)
print(f'for autoencoder: accuracy original = {acc_test}\naccuracy noisy = {acc_test_noisy}')

#4
plt.figure()
for i in range(5):
    plt.subplot(4, 5, i + 1)
    plt.imshow(X_test[i], cmap='gray')
    plt.axis('off')
    plt.subplot(4, 5, i + 6)
    plt.imshow(X_test_noisy[i], cmap='gray')
    plt.axis('off')
    plt.subplot(4, 5, i + 11)
    plt.imshow(rec_test[i], cmap='gray')
    plt.axis('off')
    plt.subplot(4, 5, i + 16)
    plt.imshow(rec_test_noisy[i], cmap='gray')
    plt.axis('off')
plt.show()

#5
model_denoising = ConvAutoencoder()
model_denoising.compile(optimizer='adam', loss='mse')
model_denoising.fit(X_train_noisy, X_train, epochs=10, batch_size=64, validation_data=(X_test_noisy, X_test))

rec_test = model_denoising.predict(X_test)
rec_test_noisy = model_denoising.predict(X_test_noisy)

plt.figure()
for i in range(5):
    plt.subplot(4, 5, i + 1)
    plt.imshow(X_test[i], cmap='gray')
    plt.axis('off')
    plt.subplot(4, 5, i + 6)
    plt.imshow(X_test_noisy[i], cmap='gray')
    plt.axis('off')
    plt.subplot(4, 5, i + 11)
    plt.imshow(rec_test[i], cmap='gray')
    plt.axis('off')
    plt.subplot(4, 5, i + 16)
    plt.imshow(rec_test_noisy[i], cmap='gray')
    plt.axis('off')
plt.show()
