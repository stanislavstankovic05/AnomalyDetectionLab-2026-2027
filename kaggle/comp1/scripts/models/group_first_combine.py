import numpy as np
from scipy.stats import rankdata

from model import Model


class GroupFirst(Model):

    def __init__(self, data, group_model, rest_model, name=None):
        super().__init__(data)
        self.group_model = group_model
        self.rest_model = rest_model
        self._name = name or f"{group_model.name}_then_{rest_model.name}"

    @property
    def name(self):
        return self._name

    def predict(self):
        group = self.group_model.predict()
        rest = self.rest_model.predict()
        self.in_group = group > 0
        return np.where(self.in_group, len(group) + rankdata(group), rankdata(rest))

    def scale(self, raw):
        return self.min_max(raw)
