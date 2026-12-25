import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from pyod.models.lof import LOF

#1
data = np.loadtxt('./ca-AstroPh.txt', dtype=int)
data = data[:1500]

graph = nx.Graph()

for node1, node2 in data:
    if graph.has_edge(node1, node2):
        graph[node1][node2]["weight"] += 1
    else:
        graph.add_edge(node1, node2, weight=1)

print(graph.number_of_nodes(), graph.number_of_edges())

#2
nodes = {}
edges = {}
W = {}
lambda_w = {}

for node in graph.nodes:
    egonet = nx.ego_graph(graph, node)
    nodes[node] = graph.degree(node)
    edges[node] = egonet.number_of_edges()
    W[node] = egonet.size(weight="weight")
    eigenvalues, eigenvectors = np.linalg.eigh(nx.to_numpy_array(egonet, weight="weight"))
    lambda_w[node] = np.max(eigenvalues)

nx.set_node_attributes(graph, nodes, "nodes")
nx.set_node_attributes(graph, edges, "edges")
nx.set_node_attributes(graph, W, "W")
nx.set_node_attributes(graph, lambda_w, "lambda_w")

print(list(graph.nodes(data=True))[:5])


#3
x = np.array([graph.nodes[node]["nodes"] for node in graph.nodes])
y = np.array([graph.nodes[node]["edges"] for node in graph.nodes])

model = LinearRegression()
model.fit(np.log(x).reshape(-1, 1), np.log(y))

constant = np.exp(model.intercept_)
theta = model.coef_[0]

y_pred = constant * x ** theta
score = np.maximum(y, y_pred) / np.minimum(y, y_pred) * np.log(np.abs(y - y_pred) + 1)

print(constant, theta)
print(np.sort(score)[::-1][:10])

#4
node_list = np.array(graph.nodes)
index = np.argsort(score)[::-1]
top_nodes = node_list[index[:10]]

colors = ["tab:red" if node in top_nodes else "tab:blue" for node in graph.nodes]

plt.figure()
nx.draw(graph, node_color=colors, node_size=20)
plt.show()

#5
X = np.column_stack((x, y))

model_lof = LOF(n_neighbors=800)
model_lof.fit(X)
score_lof = model_lof.decision_scores_

score_norm = (score - np.min(score)) / (np.max(score) - np.min(score))
score_lof_norm = (score_lof - np.min(score_lof)) / (np.max(score_lof) - np.min(score_lof))
score_final = score_norm + score_lof_norm

index = np.argsort(score_final)[::-1]
top_nodes_final = node_list[index[:10]]

colors = ["tab:red" if node in top_nodes_final else "tab:blue" for node in graph.nodes]

plt.figure()
nx.draw(graph, node_color=colors, node_size=20)
plt.show()
