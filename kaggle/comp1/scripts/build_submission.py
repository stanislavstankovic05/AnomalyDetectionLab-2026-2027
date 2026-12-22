import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from data import Data
from model import Model
from models import (LOF, BaggedLikelihoodRatio, BaggedRarity, BaggedStudentRarity, GaussianMixtureModel,
                    GroupAndIndividual, KNNDistance, LikelihoodRatio, Mahalanobis, RobustMahalanobis,
                    TinyBlobEnsemble, TinyBlobGMM)

BAGGED_MODELS = {
    "bag25": dict(),
    "bag25_50": dict(n_fits=50),
    "bag25_50_edges": dict(n_fits=50, edges=(0.75, 0.5)),
    "bag30": dict(n_components=30),
    "bag35": dict(n_components=35),
    "bag40": dict(n_components=40),
    "bag_quantile": dict(transform="quantile"),
    "bag_yeojohnson": dict(transform="yeojohnson"),
    "bayes": dict(n_components=40, n_fits=5, sample=1.0, bayesian=True, max_iter=200, dead_share=0.0002),
    "bayes_bagged": dict(n_components=40, n_fits=20, bayesian=True, max_iter=200),
}

RARITY_MODELS = {
    "rarity4": dict(n_components=4),
    "rarity5": dict(n_components=5),
    "rarity15": dict(n_components=15),
    "rarity20": dict(n_components=20),
    "rarity_full": dict(sample=1.0),
    "rarity_rows50": dict(sample=0.5),
    "rarity_rows30": dict(sample=0.3),
    "rarity_rows10": dict(sample=0.1),
    "rarity_feat70": dict(features=0.7),
    "rarity_feat50": dict(features=0.5),
    "rarity_robust": dict(robust=True),
}

KNN_MODELS = {
    "knn500": dict(),
    "knn500_quantile": dict(transform="quantile"),
    "knn500_yeojohnson": dict(transform="yeojohnson"),
}

SINGLE_MODELS = {
    "try1": (Mahalanobis, dict(k=2)),
    "try2": (Mahalanobis, dict(k=3)),
    "try3": (Mahalanobis, dict(k=4)),
    "submission_lof200": (LOF, dict(k=200)),
    "pca16d": (RobustMahalanobis, dict(k=16)),
    "features_gmm2": (GaussianMixtureModel, dict(k=None, n_components=2)),
    "pca16d_gmm40_1": (TinyBlobGMM, dict(k=16, n_components=40, max_iter=300)),
    "gmm_normal": (TinyBlobGMM, dict()),
    "gmm_robust_whiten": (TinyBlobGMM, dict(n_components=20, prep="robust_whiten")),
    "gmm_datatype_average": (TinyBlobEnsemble, dict()),
    "gmm_grouping": (GroupAndIndividual, dict(combine="groups_first")),
    "gmm_likelihood_ratio": (LikelihoodRatio, dict()),
}

BEST_MODEL = "bag25_50"

GROUP_THEN_REST = {
    "gmm_bayesian_knn500": ("bayes", ["knn500"]),
    "gmm_bayesian_bagged_knn500": ("bayes_bagged", ["knn500"]),
    "gmm_bagged_knn500": ("bag25", ["knn500"]),
    "gmm_bagged_quantile_knn500": ("bag_quantile", ["knn500_quantile"]),
    "gmm_bagged_quantile_knn500_zknn": ("bag_quantile", ["knn500"]),
    "gmm_bagged_yeojohnson_knn500": ("bag_yeojohnson", ["knn500_yeojohnson"]),
    "gmm_bagged_yeojohnson_knn500_zknn": ("bag_yeojohnson", ["knn500"]),
    "gmm_bagged_knn500_rarity": ("bag25", ["knn500", "bag25"]),
    "gmm_bagged_rarity": ("bag25", ["bag25"]),
    "gmm_bagged_rarity4": ("bag25", ["rarity4"]),
    "gmm_bagged_rarity5": ("bag25", ["rarity5"]),
    "gmm_bagged_rarity15": ("bag25", ["rarity15"]),
    "gmm_bagged_rarity20": ("bag25", ["rarity20"]),
    "gmm_bagged_rarity30": ("bag25", ["bag30"]),
    "gmm_bagged_rarity35": ("bag25", ["bag35"]),
    "gmm_bagged_rarity40": ("bag25", ["bag40"]),
    "gmm_bagged30_rarity30": ("bag30", ["bag30"]),
    "gmm_bagged35_rarity35": ("bag35", ["bag35"]),
    "gmm_bagged40_rarity40": ("bag40", ["bag40"]),
    "gmm_bagged50_rarity": (BEST_MODEL, [BEST_MODEL]),
    "gmm_bagged50_rarity_avg5_25": (BEST_MODEL, ["rarity5", BEST_MODEL]),
    "gmm_bagged50_rarity_avg4_25": (BEST_MODEL, ["rarity4", BEST_MODEL]),
    "gmm_bagged50_rarity_avg15_25": (BEST_MODEL, ["rarity15", BEST_MODEL]),
    "gmm_bagged50_rarity_avg5_15_25": (BEST_MODEL, ["rarity5", "rarity15", BEST_MODEL]),
    "gmm_bagged50_rarity_avg4_5_15_20_25": (BEST_MODEL, ["rarity4", "rarity5", "rarity15", "rarity20", BEST_MODEL]),
    "gmm_bagged50_rarity_full": (BEST_MODEL, ["rarity_full"]),
    "gmm_bagged50_rarity_robust": (BEST_MODEL, ["rarity_robust"]),
    "gmm_bagged50_rarity_rows50": (BEST_MODEL, ["rarity_rows50"]),
    "gmm_bagged50_rarity_rows30": (BEST_MODEL, ["rarity_rows30"]),
    "gmm_bagged50_rarity_rows10": (BEST_MODEL, ["rarity_rows10"]),
    "gmm_bagged50_rarity_feat70": (BEST_MODEL, ["rarity_feat70"]),
    "gmm_bagged50_rarity_feat50": (BEST_MODEL, ["rarity_feat50"]),
    "gmm_bagged50_rarity_ensemble": (
        BEST_MODEL, [BEST_MODEL, "rarity_rows50", "rarity_rows30", "rarity15", "rarity20", "rarity_full"]),
    "gmm_bagged50_rarity_student": (BEST_MODEL, ["student"]),
    "gmm_bagged50_rarity_gauss_student": (BEST_MODEL, [BEST_MODEL, "student"]),
    "gmm_rarity_exp075": (BEST_MODEL, ["bag25_50_edges@0.75"]),
    "gmm_rarity_exp050": (BEST_MODEL, ["bag25_50_edges@0.5"]),
}

REORDERED_GROUP = {
    "gmm_bagged_rarity_inside_rarity": "rarity",
    "gmm_bagged_rarity_inside_both": "both",
}

LONE_POINTS = {
    "gmm_bagged50_rarity_lone": BEST_MODEL,
    "gmm_bagged50_rarity_student_lone": "student",
}

EXPONENTIAL_EXCESS = {
    "gmm_rarity_excess": BEST_MODEL,
}

ENSEMBLES = {
    "ensemble_top5": [
        "gmm_bagged50_rarity",
        "gmm_bagged_rarity",
        "gmm_bagged50_rarity_rows30",
        "gmm_bagged50_rarity_student",
        "gmm_bagged50_rarity_full",
    ],
}

SUBMISSIONS = [*SINGLE_MODELS, *GROUP_THEN_REST, *REORDERED_GROUP, *LONE_POINTS, *EXPONENTIAL_EXCESS, *ENSEMBLES]


class SubmissionBuilder:

    def __init__(self, data, folder, fresh=False):
        self.data = data
        self.folder = Path(folder)
        self.fresh = fresh
        self.loaded_models = {}
        self.folder.mkdir(parents=True, exist_ok=True)

    def rank(self, scores):
        return rankdata(scores) / len(scores)

    def fit_model(self, model_name):
        if model_name in BAGGED_MODELS:
            model = BaggedLikelihoodRatio(self.data, **BAGGED_MODELS[model_name])
            results = {"group": model.predict(), "rarity": model.rarity}
            for edge in model.edge_rarity:
                results[f"rarity_edge{edge}"] = model.edge_rarity[edge]
            return results

        if model_name in RARITY_MODELS:
            model = BaggedRarity(self.data, **RARITY_MODELS[model_name])
        elif model_name in KNN_MODELS:
            model = KNNDistance(self.data, k=500, **KNN_MODELS[model_name])
        elif model_name == "student":
            in_group = self.group(BEST_MODEL) > 0
            model = BaggedStudentRarity(self.data, n_fits=15, exclude=in_group)
        else:
            raise KeyError(model_name)
        return {"v": model.predict()}

    def load_or_fit(self, model_name):
        if model_name in self.loaded_models:
            return self.loaded_models[model_name]

        path = self.folder / f"{model_name}.npz"
        if path.exists() and not self.fresh:
            results = dict(np.load(path))
        else:
            start = time.time()
            print(f"  fitting {model_name} ...", flush=True)
            results = self.fit_model(model_name)
            np.savez(path, **results)
            print(f"  {model_name} done in {time.time() - start:.0f}s", flush=True)

        self.loaded_models[model_name] = results
        return results

    def group(self, model_name):
        results = self.load_or_fit(model_name)
        return results["group"]

    def rest(self, model_name):
        if "@" in model_name:
            bagged_name, edge = model_name.split("@")
            results = self.load_or_fit(bagged_name)
            return results[f"rarity_edge{edge}"]

        results = self.load_or_fit(model_name)
        if model_name in BAGGED_MODELS:
            return results["rarity"]
        return results["v"]

    def group_first(self, group, group_order, rest):
        return np.where(group > 0, 3 + self.rank(group_order), self.rank(rest))

    def lone_bonus(self, group, rest, n_top=3000):
        data_whitened = self.data.whiten_features()
        lengths = np.linalg.norm(data_whitened, axis=1, keepdims=True)
        directions = data_whitened / lengths

        others = np.where(group <= 0)[0]
        order = np.argsort(-rest[others])
        top = others[order[:n_top]]

        similarity = directions[top] @ directions[group <= 0].T
        n_neighbors = np.sum(similarity > 0.8, axis=1) - 1
        lone_score = rest[top] - np.log1p(n_neighbors)
        new_order = np.argsort(np.argsort(lone_score))

        new_scores = rest.copy()
        new_scores[top] = np.sort(rest[top])[new_order]
        return new_scores

    def exponential_excess(self, group, width=4, fit_from=10, fit_to=20):
        distance = np.linalg.norm(self.data.whiten_features(), axis=1)
        bin_edges = np.arange(4, distance.max() + width, width)
        bin_middle = (bin_edges[:-1] + bin_edges[1:]) / 2
        n_seen, _ = np.histogram(distance[group <= 0], bin_edges)

        used_in_fit = (bin_middle >= fit_from) & (bin_middle <= fit_to)
        slope, intercept = np.polyfit(bin_middle[used_in_fit], np.log(n_seen[used_in_fit]), 1)
        n_expected = np.exp(intercept + slope * bin_middle)

        chance = np.zeros(len(n_seen))
        for i in range(len(n_seen)):
            if n_seen[i] > 0 and bin_edges[i] >= fit_to:
                chance[i] = max(0, 1 - n_expected[i] / n_seen[i])
            if i > 0:
                chance[i] = max(chance[i], chance[i - 1])

        point_bin = np.digitize(distance, bin_edges) - 1
        point_bin = np.clip(point_bin, 0, len(chance) - 1)
        excess = chance[point_bin]
        excess[distance < bin_edges[0]] = 0
        return excess

    def build_single(self, name):
        model_class, settings = SINGLE_MODELS[name]
        model = model_class(self.data, **settings)
        return model.scores()

    def build_group_then_rest(self, name):
        group_name, rest_names = GROUP_THEN_REST[name]
        group = self.group(group_name)
        ranks = []
        for rest_name in rest_names:
            ranks.append(self.rank(self.rest(rest_name)))
        return self.group_first(group, group, np.mean(ranks, axis=0))

    def build_reordered(self, name):
        group = self.group("bag25")
        rarity = self.rest("bag25")
        group_order = self.rank(rarity)
        if REORDERED_GROUP[name] == "both":
            group_order = (self.rank(group) + self.rank(rarity)) / 2
        return self.group_first(group, group_order, rarity)

    def build_lone(self, name):
        group = self.group(BEST_MODEL)
        rest = self.rest(LONE_POINTS[name])
        return self.group_first(group, group, self.lone_bonus(group, rest))

    def build_excess(self, name):
        group = self.group(BEST_MODEL)
        rest = self.rest(EXPONENTIAL_EXCESS[name])
        rest_score = self.exponential_excess(group) + self.rank(rest) * 1e-3
        return self.group_first(group, group, rest_score)

    def build_ensemble(self, name):
        ranks = []
        for submission_name in ENSEMBLES[name]:
            scores = self.build(submission_name)
            ranks.append(self.rank(scores))
        return np.mean(ranks, axis=0)

    def build(self, name):
        if name in SINGLE_MODELS:
            return self.build_single(name)
        if name in GROUP_THEN_REST:
            return self.build_group_then_rest(name)
        if name in REORDERED_GROUP:
            return self.build_reordered(name)
        if name in LONE_POINTS:
            return self.build_lone(name)
        if name in EXPONENTIAL_EXCESS:
            return self.build_excess(name)
        return self.build_ensemble(name)

    def save(self, name, folder):
        scores = Model.min_max(self.build(name))
        path = folder / f"{name}.csv"
        submission = pd.DataFrame({"id": self.data.ids, "score": scores})
        submission.to_csv(path, index=False)
        print(f"  saved {path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--out", default=Path(__file__).parent.parent / "output")
    args = parser.parse_args()

    if args.list:
        for name in SUBMISSIONS:
            print(name)
        parser.exit()

    names = SUBMISSIONS if args.all else args.names
    if len(names) == 0:
        parser.error("no submission name given (see --list)")
    for name in names:
        if name not in SUBMISSIONS:
            parser.error(f"unknown: {name} (see --list)")

    folder = Path(args.out) / "submissions"
    folder.mkdir(parents=True, exist_ok=True)
    builder = SubmissionBuilder(Data(), Path(args.out) / "cache", args.fresh)
    for name in names:
        print(name, flush=True)
        builder.save(name, folder)
