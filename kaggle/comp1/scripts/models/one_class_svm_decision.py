import numpy as np
from sklearn.svm import OneClassSVM

from model import Model


class OneClassSVMModel(Model):

    def __init__(self, data, whiten=False, nu=0.01, n_fit=None, seed=0):
        super().__init__(data, whiten)
        self.nu = nu
        self.n_fit = n_fit
        self.seed = seed

    @property
    def name(self):
        return f"ocsvm{self.suffix}"

    def predict(self):
        data_points = self.inputs()
        train = data_points
        if self.n_fit is not None:
            rng = np.random.default_rng(self.seed)
            rows = rng.choice(len(data_points), self.n_fit, replace=False)
            train = data_points[rows]

        svm = OneClassSVM(kernel="rbf", gamma="scale", nu=self.nu)
        svm.fit(train)
        return -svm.decision_function(data_points)

    def scale(self, raw):
        return self.min_max(raw)
