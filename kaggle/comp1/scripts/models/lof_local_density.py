from sklearn.neighbors import LocalOutlierFactor

from model import Model


class LOF(Model):

    def __init__(self, data, k=200, whiten=False):
        super().__init__(data, whiten)
        self.k = k

    @property
    def name(self):
        return f"lof{self.k}{self.suffix}"

    def predict(self):
        lof = LocalOutlierFactor(n_neighbors=self.k, algorithm="brute", n_jobs=-1).fit(self.inputs())
        return -lof.negative_outlier_factor_

    def scale(self, raw):
        return self.min_max(raw)
