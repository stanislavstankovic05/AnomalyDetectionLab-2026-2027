import numpy as np
from joblib import Parallel, delayed
from scipy.stats import rankdata

from model import Model
from .gmm_tiny_blob import TinyBlobGMM


class TinyBlobEnsemble(Model):

    def __init__(self, data, components=(25, 30, 35), seeds=(0, 1, 2), blob_range=(0.001, 0.0025), n_jobs=5):
        super().__init__(data)
        self.components = components
        self.seeds = seeds
        self.blob_range = blob_range
        self.n_jobs = n_jobs
        self.runs = []

    @property
    def name(self):
        return "gmm_tiny_average"

    def run_one(self, n_components, seed):
        model = TinyBlobGMM(self.data, n_components=n_components, seed=seed)
        scores = model.predict()
        tiny_blob = np.argmin(model.gmm.weights_)
        memberships = model.gmm.predict_proba(model.inputs())
        return {
            "n_components": n_components,
            "seed": seed,
            "smallest": model.smallest_blob,
            "scores": scores,
            "membership": memberships[:, tiny_blob],
        }

    def predict(self):
        jobs = []
        for n_components in self.components:
            for seed in self.seeds:
                jobs.append(delayed(self.run_one)(n_components, seed))
        results = Parallel(n_jobs=self.n_jobs)(jobs)

        low, high = self.blob_range
        self.runs = []
        ranks = []
        memberships = []
        for run in results:
            usable = low <= run["smallest"] <= high
            self.runs.append((run["n_components"], run["seed"], run["smallest"], usable))
            if usable:
                ranks.append(rankdata(run["scores"]))
                memberships.append(run["membership"])

        if len(ranks) == 0:
            raise ValueError(f"no run has a blob inside {self.blob_range}: {self.runs}")

        self.membership = np.mean(memberships, axis=0)
        return np.mean(ranks, axis=0)

    def scale(self, raw):
        return self.min_max(raw)
