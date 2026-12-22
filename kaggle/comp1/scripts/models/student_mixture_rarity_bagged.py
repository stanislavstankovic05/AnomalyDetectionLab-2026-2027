import numpy as np
from joblib import Parallel, delayed
from scipy.linalg import solve_triangular
from scipy.optimize import brentq
from scipy.special import digamma, gammaln, logsumexp
from sklearn.cluster import KMeans

from model import Model


class StudentMixture:

    def __init__(self, n_components=25, max_iter=100, tol=1e-3, seed=0, reg=1e-6):
        self.n_components = n_components
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed
        self.reg = reg

    def blob_densities(self, data_points):
        n_points, n_features = data_points.shape
        log_density = np.zeros((n_points, self.n_components))
        squared_distance = np.zeros((n_points, self.n_components))

        for blob in range(self.n_components):
            dof = self.dofs_[blob]
            cholesky_factor = self.chols_[blob]
            difference = data_points - self.means_[blob]
            scaled = solve_triangular(cholesky_factor, difference.T, lower=True)
            distance = np.sum(scaled ** 2, axis=0)

            height = np.log(self.weights_[blob])
            height += gammaln((dof + n_features) / 2) - gammaln(dof / 2)
            height -= n_features / 2 * np.log(dof * np.pi)
            height -= np.log(np.diag(cholesky_factor)).sum()

            squared_distance[:, blob] = distance
            log_density[:, blob] = height - (dof + n_features) / 2 * np.log1p(distance / dof)
        return log_density, squared_distance

    @staticmethod
    def dof_equation(dof, constant):
        return -digamma(dof / 2) + np.log(dof / 2) + constant

    def new_dof(self, old_dof, membership, point_weight, n_features):
        average = np.sum(membership * (np.log(point_weight) - point_weight)) / (membership.sum() + 1e-9)
        half = (old_dof + n_features) / 2
        constant = 1 + average + digamma(half) - np.log(half)

        if self.dof_equation(200.0, constant) > 0:
            return 200.0
        if self.dof_equation(1.0, constant) < 0:
            return 1.0
        return brentq(self.dof_equation, 1.0, 200.0, args=(constant,))

    def update_blobs(self, data_points, memberships, point_weights):
        n_features = data_points.shape[1]
        mass = memberships.sum(axis=0) + 1e-9
        self.weights_ = mass / mass.sum()
        self.means_ = np.zeros((self.n_components, n_features))
        self.chols_ = []

        for blob in range(self.n_components):
            weight = memberships[:, blob] * point_weights[:, blob]
            self.means_[blob] = weight @ data_points / (weight.sum() + 1e-9)

            difference = data_points - self.means_[blob]
            covariance = (weight[:, None] * difference).T @ difference / mass[blob]
            covariance += self.reg * np.eye(n_features)
            self.chols_.append(np.linalg.cholesky(covariance))

    def fit(self, data_points):
        n_points, n_features = data_points.shape
        kmeans = KMeans(self.n_components, n_init=1, random_state=self.seed)
        labels = kmeans.fit_predict(data_points)

        memberships = np.zeros((n_points, self.n_components))
        memberships[np.arange(n_points), labels] = 1
        point_weights = np.ones((n_points, self.n_components))
        self.dofs_ = np.full(self.n_components, 10.0)
        previous = -np.inf

        for i in range(self.max_iter):
            self.update_blobs(data_points, memberships, point_weights)

            log_density, squared_distance = self.blob_densities(data_points)
            total = logsumexp(log_density, axis=1)
            memberships = np.exp(log_density - total[:, None])
            point_weights = (self.dofs_ + n_features) / (self.dofs_ + squared_distance)

            for blob in range(self.n_components):
                self.dofs_[blob] = self.new_dof(self.dofs_[blob], memberships[:, blob], point_weights[:, blob],
                                                n_features)

            if abs(total.mean() - previous) < self.tol:
                break
            previous = total.mean()
        return self

    def score_samples(self, data_points, min_share=0.0):
        log_density, _ = self.blob_densities(data_points)
        return logsumexp(log_density[:, self.weights_ > min_share], axis=1)


class BaggedStudentRarity(Model):

    def __init__(self, data, n_components=25, n_fits=20, sample=0.7, max_iter=100, seed=0, n_jobs=5,
                 exclude=None):
        super().__init__(data)
        self.n_components = n_components
        self.n_fits = n_fits
        self.sample = sample
        self.max_iter = max_iter
        self.seed = seed
        self.n_jobs = n_jobs
        self.exclude = exclude

    @property
    def name(self):
        return f"student{self.n_components}_rarity_bag{self.n_fits}_s{round(self.sample * 100)}"

    def fit_one(self, data_whitened, seed):
        usable = np.arange(len(data_whitened))
        if self.exclude is not None:
            usable = usable[~self.exclude]

        rng = np.random.default_rng(seed)
        rows = rng.choice(usable, int(self.sample * len(usable)), replace=False)

        mixture = StudentMixture(self.n_components, self.max_iter, seed=seed)
        mixture.fit(data_whitened[rows])
        return -mixture.score_samples(data_whitened, min_share=0.0025)

    def predict(self):
        data_whitened = self.data.whiten_features()
        jobs = []
        for i in range(self.n_fits):
            jobs.append(delayed(self.fit_one)(data_whitened, self.seed + i))
        rarities = Parallel(n_jobs=self.n_jobs)(jobs)
        return np.mean(rarities, axis=0)

    def scale(self, raw):
        return self.min_max(raw)
