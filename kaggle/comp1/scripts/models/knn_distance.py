import numpy as np
from sklearn.neighbors import NearestNeighbors

from model import Model


class KNNDistance(Model):

    def __init__(self, data, k=1000, n_jobs=-1, batch=4000, transform="zscore"):
        super().__init__(data)
        self.k = k
        self.n_jobs = n_jobs
        self.batch = batch
        self.transform = transform

    @property
    def name(self):
        if self.transform == "zscore":
            return f"knn{self.k}"
        return f"knn{self.k}_{self.transform}"

    def distances(self, ks):
        data_whitened = self.data.whiten_features(transform=self.transform)
        knn = NearestNeighbors(n_neighbors=max(ks) + 1, algorithm="brute", n_jobs=self.n_jobs)
        knn.fit(data_whitened)

        kth_distances = []
        for start in range(0, len(data_whitened), self.batch):
            batch = data_whitened[start:start + self.batch]
            distances, _ = knn.kneighbors(batch)
            kth_distances.append(distances[:, ks])
        return np.concatenate(kth_distances)

    def predict(self):
        distances = self.distances([self.k])
        return distances[:, 0]

    def scale(self, raw):
        return self.min_max(raw)
