import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal
from sklearn.covariance import MinCovDet

from .gmm_density import GaussianMixtureModel


class RobustGMM(GaussianMixtureModel):

    def __init__(self, data, k=None, n_components=2, whiten=True, n_init=3, seed=0):
        super().__init__(data, k=k, n_components=n_components, whiten=whiten, n_init=n_init, seed=seed)

    @property
    def name(self):
        base = "features" if self.k is None else f"pca{self.k}d"
        return f"{base}_robustgmm{self.n_components}{self.suffix}"

    def predict(self):
        super().predict()
        data_points = self.inputs()
        labels = self.gmm.predict(data_points)

        blob_scores = []
        for blob in range(self.n_components):
            rows = labels == blob
            mcd = MinCovDet(random_state=self.seed)
            mcd.fit(data_points[rows])

            share = rows.mean()
            density = multivariate_normal(mcd.location_, mcd.covariance_)
            blob_scores.append(np.log(share) + density.logpdf(data_points))

        return -logsumexp(blob_scores, axis=0)
