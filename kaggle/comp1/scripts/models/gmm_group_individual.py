import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata

from model import Model
from .gmm_tiny_blob import TinyBlobGMM


class GroupAndIndividual(Model):

    def __init__(self, data, components=(25, 30, 35, 40), seeds=(0, 1, 2), max_blob=0.0025,
                 group_share=0.01, combine="max", n_jobs=5):
        super().__init__(data)
        self.components = components
        self.seeds = seeds
        self.max_blob = max_blob
        self.group_share = group_share
        self.combine = combine
        self.n_jobs = n_jobs
        self.results = None

    @property
    def name(self):
        return f"gmm_group_individual_{self.combine}"

    def run_one(self, n_components, seed):
        model = TinyBlobGMM(self.data, n_components=n_components, seed=seed)
        group = model.predict()
        gmm = model.gmm
        data_points = model.inputs()
        own_blob = gmm.predict(data_points)

        individual = np.zeros(len(data_points))
        for blob in range(n_components):
            rows = own_blob == blob
            individual[rows] = self.mahalanobis(data_points[rows], gmm.means_[blob], gmm.covariances_[blob])

        return {
            "n_components": n_components,
            "seed": seed,
            "smallest": gmm.weights_.min(),
            "group": group,
            "individual": individual,
            "own_share": gmm.weights_[own_blob],
        }

    def fit(self):
        if self.results is not None:
            return self

        jobs = []
        for n_components in self.components:
            for seed in self.seeds:
                jobs.append(delayed(self.run_one)(n_components, seed))
        self.results = Parallel(n_jobs=self.n_jobs)(jobs)

        self.runs = []
        group_ranks = []
        individual_ranks = []
        small_blob = []
        for run in self.results:
            usable = run["smallest"] <= self.max_blob
            self.runs.append((run["n_components"], run["seed"], run["smallest"], usable))
            if usable:
                group_ranks.append(rankdata(run["group"]))
                individual_ranks.append(rankdata(run["individual"]))
                small_blob.append(run["own_share"] < self.group_share)

        self.group = np.mean(group_ranks, axis=0)
        self.individual = np.mean(individual_ranks, axis=0)
        self.in_group = np.mean(small_blob, axis=0) > 0.5
        return self

    def predict(self):
        self.fit()
        group = rankdata(self.group)
        individual = rankdata(self.individual)
        if self.combine == "max":
            return np.maximum(group, individual) + 1e-6 * (group + individual)
        return np.where(self.in_group, len(group) + group, individual)

    def scale(self, raw):
        return self.min_max(raw)
