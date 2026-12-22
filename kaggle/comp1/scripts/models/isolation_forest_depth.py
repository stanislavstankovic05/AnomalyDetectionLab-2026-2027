from sklearn.ensemble import IsolationForest

from model import Model


class IsolationForestModel(Model):

    def __init__(self, data, whiten=False, n_estimators=300, seed=0):
        super().__init__(data, whiten)
        self.n_estimators = n_estimators
        self.seed = seed

    @property
    def name(self):
        return f"iforest{self.suffix}"

    @staticmethod
    def forest_scores(X, n_estimators, seed, train=None):
        forest = IsolationForest(n_estimators=n_estimators, random_state=seed, n_jobs=-1)
        if train is None:
            forest.fit(X)
        else:
            forest.fit(X[train])
        return -forest.score_samples(X)

    def predict(self):
        return self.forest_scores(self.inputs(), self.n_estimators, self.seed)
