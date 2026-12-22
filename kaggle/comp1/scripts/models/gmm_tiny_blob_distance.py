import numpy as np

from .gmm_tiny_blob import TinyBlobGMM


class TinyBlobDistance(TinyBlobGMM):

    @property
    def name(self):
        base = "features" if self.k is None else f"pca{self.k}d"
        return f"{base}_gmm{self.n_components}_tinydist{self.suffix}"

    def predict(self):
        super().predict()
        self.tiny_blob = np.argmin(self.gmm.weights_)
        mean = self.gmm.means_[self.tiny_blob]
        covariance = self.gmm.covariances_[self.tiny_blob]
        return -self.mahalanobis(self.inputs(), mean, covariance)
