import numpy as np

from .gmm_density import GaussianMixtureModel


class TinyBlobGMM(GaussianMixtureModel):

    def __init__(self, data, k=None, n_components=25, whiten=True, n_init=1, max_iter=100, seed=0, prep="standard"):
        super().__init__(data, k=k, n_components=n_components, whiten=whiten, n_init=n_init,
                         max_iter=max_iter, seed=seed, prep=prep)

    @property
    def name(self):
        base = "features" if self.k is None else f"pca{self.k}d"
        prep = "" if self.prep == "standard" else f"_{self.prep}"
        return f"{base}_gmm{self.n_components}_tiny{prep}{self.suffix}"

    def predict(self):
        super().predict()
        shares = self.gmm.weights_
        self.smallest_blob = shares.min()

        memberships = self.gmm.predict_proba(self.inputs())
        return memberships @ -np.log(shares)
