import copy

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.covariance import MinCovDet
from torch import nn

from model import Model


class AutoencoderNet(nn.Module):

    def __init__(self, n_features, hidden, bottleneck):
        super().__init__()
        self.encoder = self.make_layers(n_features, hidden, bottleneck)
        self.decoder = self.make_layers(bottleneck, hidden[::-1], n_features)

    def make_layers(self, n_inputs, hidden, n_outputs):
        layers = []
        size = n_inputs
        for next_size in hidden:
            layers.append(nn.Linear(size, next_size))
            layers.append(nn.SiLU())
            size = next_size
        layers.append(nn.Linear(size, n_outputs))
        return nn.Sequential(*layers)

    def forward(self, x):
        return self.decoder(self.encoder(x))


class Autoencoder(Model):

    def __init__(self, data, bottleneck=16, hidden=(64, 32), score="both", rounds=2, drop=0.02,
                 epochs=150, batch_size=1024, lr=1e-3, patience=5, val=0.1, seed=0):
        super().__init__(data)
        self.bottleneck = bottleneck
        self.hidden = hidden
        self.score = score
        self.rounds = rounds
        self.drop = drop
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.patience = patience
        self.val = val
        self.seed = seed
        self.history = []

    @property
    def name(self):
        return f"ae{self.bottleneck}_{self.score}"

    def train_epoch(self, net, optimizer, loss_fn, X_train):
        net.train()
        order = torch.randperm(len(X_train))
        for rows in order.split(self.batch_size):
            x = X_train[rows]
            optimizer.zero_grad()
            loss = loss_fn(net(x), x)
            loss.backward()
            optimizer.step()

    def train_net(self, X, rng):
        torch.manual_seed(int(rng.integers(2 ** 31)))
        order = rng.permutation(len(X))
        n_val = int(len(X) * self.val)
        X_val = torch.from_numpy(X[order[:n_val]])
        X_train = torch.from_numpy(X[order[n_val:]])

        net = AutoencoderNet(X.shape[1], self.hidden, self.bottleneck)
        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()

        best = np.inf
        best_state = None
        bad_epochs = 0
        losses = []
        for epoch in range(self.epochs):
            self.train_epoch(net, optimizer, loss_fn, X_train)

            net.eval()
            with torch.no_grad():
                val_loss = loss_fn(net(X_val), X_val).item()
            losses.append(val_loss)

            if val_loss < best - 1e-5:
                best = val_loss
                best_state = copy.deepcopy(net.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
            if bad_epochs >= self.patience:
                break

        net.load_state_dict(best_state)
        net.eval()
        return net, losses

    def fit_scores(self):
        X = self.data.standardize().astype(np.float32)
        X_all = torch.from_numpy(X)
        rng = np.random.default_rng(self.seed)
        keep = np.ones(len(X), dtype=bool)
        self.history = []

        for i in range(self.rounds):
            self.net, losses = self.train_net(X[keep], rng)
            with torch.no_grad():
                difference = self.net(X_all) - X_all
            recon = (difference ** 2).sum(dim=1).numpy()
            self.history.append({"rows": int(keep.sum()), "epochs": len(losses), "val_loss": min(losses)})
            keep = recon < np.quantile(recon, 1 - self.drop)

        with torch.no_grad():
            codes = self.net.encoder(X_all).numpy().astype(np.float64)
        mcd = MinCovDet(random_state=self.seed)
        mcd.fit(codes[keep])
        latent = np.sqrt(mcd.mahalanobis(codes))
        return recon, latent

    def predict(self):
        self.recon, self.latent = self.fit_scores()
        if self.score == "recon":
            return self.recon
        if self.score == "latent":
            return self.latent
        return (rankdata(self.recon) + rankdata(self.latent)) / 2

    def scale(self, raw):
        return self.min_max(raw)
