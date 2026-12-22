import numpy as np
from scipy.stats import rankdata

from model import Model
from .pca_mahalanobis_robust import RobustMahalanobis
from .gmm_tiny_blob_ensemble import TinyBlobEnsemble


class GroupThenExtremes(Model):

    def __init__(self, data, components=(25, 30, 35, 40), seeds=(0, 1, 2, 3), threshold=0.5, k=16, n_jobs=5):
        super().__init__(data)
        self.ensemble = TinyBlobEnsemble(data, components=components, seeds=seeds, n_jobs=n_jobs)
        self.threshold = threshold
        self.k = k

    @property
    def name(self):
        return "gmm_group_then_extremes"

    def predict(self):
        self.group_rank = self.ensemble.predict()
        self.in_group = self.ensemble.membership > self.threshold

        extremes = RobustMahalanobis(self.data, self.k)
        self.extreme = rankdata(extremes.predict())
        return np.where(self.in_group, len(self.group_rank) + self.group_rank, self.extreme)

    def scale(self, raw):
        return self.min_max(raw)
