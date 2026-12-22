import numpy as np
from sklearn.mixture import GaussianMixture

from model import Model


class GaussianMixtureModel(Model):

    def __init__(self, data, k=16, n_components=3, covariance_type="full", whiten=False, n_init=3, seed=0,
                 trim=0.0, rounds=3, max_iter=100, prep="standard"):
        super().__init__(data, whiten)
        self.max_iter = max_iter
        self.prep = prep
        self.trim = trim
        self.rounds = rounds
        self.k = k
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.n_init = n_init
        self.seed = seed
        self.gmm = None

    @property
    def name(self):
        base = "features" if self.k is None else f"pca{self.k}d"
        covariance = "" if self.covariance_type == "full" else f"_{self.covariance_type}"
        robust = f"_robust{round(self.trim * 100)}" if self.trim > 0 else ""
        prep = "" if self.prep == "standard" else f"_{self.prep}"
        return f"{base}_gmm{self.n_components}{covariance}{robust}{prep}{self.suffix}"

    def inputs(self):
        return self.data.prepare(self.k, self.whiten, self.prep)

    def fit_gmm(self, points):
        gmm = GaussianMixture(n_components=self.n_components, covariance_type=self.covariance_type,
                              n_init=self.n_init, random_state=self.seed, max_iter=self.max_iter)
        gmm.fit(points)
        return gmm

    def predict(self):
        data_points = self.inputs()
        train = data_points
        self.gmm = self.fit_gmm(train)
        score = -self.gmm.score_samples(data_points)

        if self.trim > 0:
            for i in range(self.rounds - 1):
                train = data_points[score < np.quantile(score, 1 - self.trim)]
                self.gmm = self.fit_gmm(train)
                score = -self.gmm.score_samples(data_points)
            train = data_points[score < np.quantile(score, 1 - self.trim)]

        self.bic = self.gmm.bic(train)
        return score

    def scale(self, raw):
        return self.min_max(raw)
