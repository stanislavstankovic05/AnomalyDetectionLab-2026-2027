import numpy as np
from joblib import Parallel, delayed
from scipy.special import logsumexp
from scipy.stats import rankdata

from model import Model
from .gmm_tiny_blob import TinyBlobGMM


class LikelihoodRatio(Model):

    def __init__(self, data, components=(25, 30, 35, 40), seeds=(0, 1, 2), tiny_share=0.0025,
                 min_share=0.001, n_jobs=5):
        super().__init__(data)
        self.components = components
        self.seeds = seeds
        self.tiny_share = tiny_share
        self.min_share = min_share
        self.n_jobs = n_jobs

    @property
    def name(self):
        return "gmm_likelihood_ratio"

    def run_one(self, n_components, seed):
        model = TinyBlobGMM(self.data, n_components=n_components, seed=seed)
        model.predict()
        shares = model.gmm.weights_
        tiny = shares <= self.tiny_share
        normal = shares > self.tiny_share

        ratio = None
        if tiny.any():
            blob_scores = model.gmm._estimate_weighted_log_prob(model.inputs())
            tiny_score = logsumexp(blob_scores[:, tiny], axis=1)
            normal_score = blob_scores[:, normal].max(axis=1)
            ratio = tiny_score - normal_score

        return {"n_components": n_components, "seed": seed, "smallest": shares.min(), "ratio": ratio}

    def predict(self):
        jobs = []
        for n_components in self.components:
            for seed in self.seeds:
                jobs.append(delayed(self.run_one)(n_components, seed))
        results = Parallel(n_jobs=self.n_jobs)(jobs)

        self.runs = []
        self.ratios = []
        for run in results:
            usable = run["ratio"] is not None and run["smallest"] >= self.min_share
            self.runs.append((run["n_components"], run["seed"], run["smallest"], usable))
            if usable:
                self.ratios.append(run["ratio"])

        if len(self.ratios) == 0:
            raise ValueError(f"no usable run: {self.runs}")

        ranks = [rankdata(ratio) for ratio in self.ratios]
        return np.mean(ranks, axis=0)

    def scale(self, raw):
        return self.min_max(raw)
