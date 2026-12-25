import numpy as np
import torch
from scipy.io import loadmat
from sklearn.metrics import roc_auc_score
from torch_geometric.nn import GCNConv
from torch_geometric.utils.convert import from_scipy_sparse_matrix

#2
data = loadmat('./ACM.mat')
X = torch.tensor(data["Attributes"].toarray(), dtype=torch.float32)
A = torch.tensor(data["Network"].toarray(), dtype=torch.float32)
y = data["Label"].ravel()
edge_index, edge_weight = from_scipy_sparse_matrix(data["Network"])


#3
class Encoder(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.conv1 = GCNConv(input_size, 128)
        self.conv2 = GCNConv(128, 64)

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))
        return x


class AttributeDecoder(torch.nn.Module):
    def __init__(self, output_size):
        super().__init__()
        self.conv1 = GCNConv(64, 128)
        self.conv2 = GCNConv(128, output_size)

    def forward(self, x, edge_index):
        x = torch.relu(self.conv1(x, edge_index))
        x = torch.relu(self.conv2(x, edge_index))
        return x


class StructureDecoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = GCNConv(64, 64)

    def forward(self, x, edge_index):
        Z = torch.relu(self.conv1(x, edge_index))
        return Z @ Z.T


class GraphAutoencoder(torch.nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.encoder = Encoder(input_size)
        self.attribute_decoder = AttributeDecoder(input_size)
        self.structure_decoder = StructureDecoder()

    def forward(self, x, edge_index):
        Z = self.encoder(x, edge_index)
        X_hat = self.attribute_decoder(Z, edge_index)
        A_hat = self.structure_decoder(Z, edge_index)
        return X_hat, A_hat


#4
def loss_function(X, X_hat, A, A_hat, alpha):
    return alpha * torch.sum((X - X_hat) ** 2) + (1 - alpha) * torch.sum((A - A_hat) ** 2)


#5
model = GraphAutoencoder(X.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
alpha = 0.8

for epoch in range(1, 51):
    optimizer.zero_grad()
    X_hat, A_hat = model(X, edge_index)
    loss = loss_function(X, X_hat, A, A_hat, alpha)
    loss.backward()
    optimizer.step()

    if epoch % 5 == 0:
        score = alpha * torch.sum((X - X_hat) ** 2, dim=1) + (1 - alpha) * torch.sum((A - A_hat) ** 2, dim=1)
        score = score.detach().numpy()
        auc = roc_auc_score(y, score)
        print(f'epoch {epoch}: loss = {loss.item()}\nauc = {auc}')
