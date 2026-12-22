import numpy as np
from joblib import Parallel, delayed
from scipy.special import logsumexp
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture

from model import Model


class BaggedMixture(Model):

    def fit_one(self, data_whitened, seed):
        rng = np.random.default_rng(seed)
        n_rows, n_columns = data_whitened.shape

        rows = np.arange(n_rows)
        if self.sample < 1:
            rows = rng.choice(n_rows, int(self.sample * n_rows), replace=False)

        data_points = data_whitened
        if self.features < 1:
            columns = rng.choice(n_columns, round(self.features * n_columns), replace=False)
            data_points = data_whitened[:, np.sort(columns)]

        if self.bayesian:
            gmm = BayesianGaussianMixture(n_components=self.n_components, weight_concentration_prior=1e-3,
                                          max_iter=self.max_iter, random_state=seed)
        else:
            gmm = GaussianMixture(n_components=self.n_components, max_iter=self.max_iter, random_state=seed)
        gmm.fit(data_points[rows])

        alive = gmm.weights_[gmm.weights_ >= 0.0002]
        edge_rarity = {}
        for edge in self.edges:
            edge_rarity[edge] = self.rarity_with_edge(gmm, data_points, edge)

        return {
            "seed": seed,
            "n_blobs": len(alive),
            "smallest": alive.min(),
            "ratio": self.likelihood_ratio(gmm, data_points),
            "rarity": self.rarity_score(gmm, data_points),
            "edge_rarity": edge_rarity,
        }

    def fit_all(self, data_whitened):
        jobs = []
        for i in range(self.n_fits):
            jobs.append(delayed(self.fit_one)(data_whitened, self.seed + i))
        return Parallel(n_jobs=self.n_jobs)(jobs)

    def likelihood_ratio(self, gmm, data_points):
        shares = gmm.weights_
        tiny = (shares >= self.dead_share) & (shares <= self.tiny_share)
        normal = shares > self.tiny_share
        if not tiny.any():
            return None

        blob_scores = gmm._estimate_weighted_log_prob(data_points)
        tiny_score = logsumexp(blob_scores[:, tiny], axis=1)
        normal_score = blob_scores[:, normal].max(axis=1)
        return tiny_score - normal_score

    def rarity_score(self, gmm, data_points):
        normal = gmm.weights_ > self.tiny_share
        blob_scores = gmm._estimate_weighted_log_prob(data_points)
        return -logsumexp(blob_scores[:, normal], axis=1)

    def rarity_with_edge(self, gmm, data_points, edge):
        blob_scores = []
        for blob in range(self.n_components):
            if gmm.weights_[blob] > self.tiny_share:
                precision = gmm.precisions_cholesky_[blob]
                scaled = (data_points - gmm.means_[blob]) @ precision
                squared_distance = np.sum(scaled ** 2, axis=1)
                height = np.log(gmm.weights_[blob]) + np.log(np.diag(precision)).sum()
                blob_scores.append(height - squared_distance ** edge / 2)
        return -logsumexp(blob_scores, axis=0)

    def scale(self, raw):
        return self.min_max(raw)


class BaggedLikelihoodRatio(BaggedMixture):

    def __init__(self, data, n_components=25, n_fits=20, sample=0.7, bayesian=False, max_iter=100,
                 seed=0, n_jobs=5, transform="zscore", dead_share=0.001, edges=()):
        super().__init__(data)
        self.edges = edges
        self.dead_share = dead_share
        self.tiny_share = 0.0025
        self.features = 1.0
        self.n_components = n_components
        self.n_fits = n_fits
        self.sample = sample
        self.bayesian = bayesian
        self.max_iter = max_iter
        self.seed = seed
        self.n_jobs = n_jobs
        self.transform = transform

    @property
    def name(self):
        kind = "bayes" if self.bayesian else "gmm"
        suffix = "" if self.transform == "zscore" else f"_{self.transform}"
        return f"{kind}{self.n_components}_lr_bag{self.n_fits}_s{round(self.sample * 100)}{suffix}"

    def predict(self):
        data_whitened = self.data.whiten_features(transform=self.transform)
        results = self.fit_all(data_whitened)

        self.runs = []
        self.fits = []
        rarities = []
        edge_rarities = {edge: [] for edge in self.edges}
        for run in results:
            usable = run["ratio"] is not None
            self.runs.append((run["seed"], run["n_blobs"], run["smallest"], usable))
            if usable:
                self.fits.append(run["ratio"])
                rarities.append(run["rarity"])
                for edge in self.edges:
                    edge_rarities[edge].append(run["edge_rarity"][edge])

        if len(self.fits) == 0:
            raise ValueError(f"no fit found a tiny blob: {self.runs}")

        self.rarity = np.mean(rarities, axis=0)
        self.edge_rarity = {}
        for edge in self.edges:
            self.edge_rarity[edge] = np.mean(edge_rarities[edge], axis=0)
        return np.mean(self.fits, axis=0)


class BaggedRarity(BaggedMixture):

    def __init__(self, data, n_components=25, n_fits=20, sample=0.7, max_iter=100, seed=0, n_jobs=5,
                 robust=False, features=1.0):
        super().__init__(data)
        self.features = features
        self.robust = robust
        self.bayesian = False
        self.edges = ()
        self.dead_share = 0.001
        self.tiny_share = 0.0025
        self.n_components = n_components
        self.n_fits = n_fits
        self.sample = sample
        self.max_iter = max_iter
        self.seed = seed
        self.n_jobs = n_jobs

    @property
    def name(self):
        robust = "_robust" if self.robust else ""
        features = f"_f{round(self.features * 100)}" if self.features < 1 else ""
        return f"gmm{self.n_components}_rarity_bag{self.n_fits}_s{round(self.sample * 100)}{robust}{features}"

    def predict(self):
        data_whitened = self.data.whiten_features(robust=self.robust)
        results = self.fit_all(data_whitened)
        rarities = [run["rarity"] for run in results]
        return np.mean(rarities, axis=0)
