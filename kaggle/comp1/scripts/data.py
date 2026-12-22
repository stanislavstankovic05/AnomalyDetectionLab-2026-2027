from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).parent.parent.parent / "fmi-anomaly-detection-2026-2027" / "data.csv"


class Data:
    def __init__(self, path=DATA_PATH):
        df = pd.read_csv(path, index_col="id")
        self.ids = df.index.to_numpy()
        self.features = df.columns.tolist()
        self.X = df.to_numpy()

    def correlation_matrix(self):
        return np.corrcoef(self.X, rowvar=False)

    def pca(self, k):
        values, vectors = np.linalg.eigh(self.correlation_matrix())
        order = np.argsort(values)[::-1][:k]
        data_projected = self.standardize() @ vectors[:, order]
        return data_projected, values[order] / values.sum()

    def robust_standardize(self):
        median = np.median(self.X, axis=0)
        mad = np.median(np.abs(self.X - median), axis=0)
        return (self.X - median) / (1.4826 * mad)

    def reshape(self, transform="zscore"):
        if transform == "zscore":
            return self.standardize()
        if transform == "quantile":
            from sklearn.preprocessing import QuantileTransformer
            return QuantileTransformer(n_quantiles=2000, output_distribution="normal",
                                       subsample=len(self.X), random_state=0).fit_transform(self.X)
        if transform == "yeojohnson":
            from sklearn.preprocessing import PowerTransformer
            return PowerTransformer(method="yeo-johnson").fit_transform(self.X)
        raise ValueError(transform)

    def whiten_features(self, robust=False, robust_scale=False, transform="zscore"):
        if robust_scale:
            X = self.robust_standardize()
        else:
            X = self.reshape(transform)
        if robust:
            from sklearn.covariance import MinCovDet
            mcd = MinCovDet(random_state=0).fit(X)
            center = mcd.location_
            covariance = mcd.covariance_
        else:
            center = X.mean(axis=0)
            covariance = np.cov(X, rowvar=False)
        values, vectors = np.linalg.eigh(covariance)
        return (X - center) @ (vectors / np.sqrt(values)) @ vectors.T

    def prepare(self, k=None, whiten=False, prep="standard"):
        if k is not None:
            data_projected, _ = self.pca(k)
            if whiten:
                return data_projected / data_projected.std(axis=0)
            return data_projected
        robust_scale = prep in ("robust_scale", "robust_both")
        robust_whiten = prep in ("robust_whiten", "robust_both")
        if not whiten:
            if robust_scale:
                return self.robust_standardize()
            return self.standardize()
        return self.whiten_features(robust=robust_whiten, robust_scale=robust_scale)

    def standardize(self):
        return (self.X - self.X.mean(axis=0)) / self.X.std(axis=0)
