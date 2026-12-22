import numpy as np
from sklearn.covariance import MinCovDet

from model import Model


class RobustMahalanobis(Model):

    def __init__(self, data, k, support_fraction=None, n_fit=None, seed=0):
        super().__init__(data)
        self.k = k
        self.support_fraction = support_fraction
        self.n_fit = n_fit
        self.seed = seed

    @property
    def name(self):
        return f"pca{self.k}d_robust"

    def predict(self):
        data_projected, _ = self.data.pca(self.k)
        train = data_projected
        if self.n_fit is not None and self.n_fit < len(data_projected):
            rng = np.random.default_rng(self.seed)
            rows = rng.choice(len(data_projected), self.n_fit, replace=False)
            train = data_projected[rows]

        mcd = MinCovDet(support_fraction=self.support_fraction, random_state=self.seed)
        mcd.fit(train)
        return np.sqrt(mcd.mahalanobis(data_projected))

    def scale(self, raw):
        return raw / raw.max()
