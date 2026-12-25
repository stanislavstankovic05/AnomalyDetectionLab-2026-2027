import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

#1
graph_regular = nx.random_regular_graph(3, 100)
graph_cliques = nx.connected_caveman_graph(10, 20)

graph = nx.union(graph_regular, graph_cliques, rename=('G', 'H'))

nodes_regular = [node for node in graph.nodes if node.startswith('G')]
nodes_cliques = [node for node in graph.nodes if node.startswith('H')]

while not nx.is_connected(graph):
    for i in range(10):
        graph.add_edge(np.random.choice(nodes_regular), np.random.choice(nodes_cliques))

plt.figure()
nx.draw(graph, node_size=20)
plt.show()

nodes = {}
edges = {}

for node in graph.nodes:
    egonet = nx.ego_graph(graph, node)
    nodes[node] = graph.degree(node)
    edges[node] = egonet.number_of_edges()

nx.set_node_attributes(graph, nodes, "nodes")
nx.set_node_attributes(graph, edges, "edges")

x = np.array([graph.nodes[node]["nodes"] for node in graph.nodes])
y = np.array([graph.nodes[node]["edges"] for node in graph.nodes])

model = LinearRegression()
model.fit(np.log(x).reshape(-1, 1), np.log(y))

constant = np.exp(model.intercept_)
theta = model.coef_[0]

y_pred = constant * x ** theta
score = np.maximum(y, y_pred) / np.minimum(y, y_pred) * np.log(np.abs(y - y_pred) + 1)

node_list = np.array(graph.nodes)
index = np.argsort(score)[::-1]
top_nodes = node_list[index[:10]]

colors = ["tab:red" if node in top_nodes else "tab:blue" for node in graph.nodes]

plt.figure()
nx.draw(graph, node_color=colors, node_size=20)
plt.show()

#2
graph_3 = nx.random_regular_graph(3, 100)
graph_5 = nx.random_regular_graph(5, 100)

graph = nx.union(graph_3, graph_5, rename=('G', 'H'))

for edge in graph.edges:
    graph.add_edge(edge[0], edge[1], weight=1)

random_nodes = np.random.choice(graph.nodes, 2, replace=False)

for node in random_nodes:
    egonet = nx.ego_graph(graph, node)
    for node1, node2 in egonet.edges:
        graph[node1][node2]["weight"] += 10

edges = {}
W = {}

for node in graph.nodes:
    egonet = nx.ego_graph(graph, node)
    edges[node] = egonet.number_of_edges()
    W[node] = egonet.size(weight="weight")

nx.set_node_attributes(graph, edges, "edges")
nx.set_node_attributes(graph, W, "W")

x = np.array([graph.nodes[node]["edges"] for node in graph.nodes])
y = np.array([graph.nodes[node]["W"] for node in graph.nodes])

model = LinearRegression()
model.fit(np.log(x).reshape(-1, 1), np.log(y))

constant = np.exp(model.intercept_)
theta = model.coef_[0]

y_pred = constant * x ** theta
score = np.maximum(y, y_pred) / np.minimum(y, y_pred) * np.log(np.abs(y - y_pred) + 1)

node_list = np.array(graph.nodes)
index = np.argsort(score)[::-1]
top_nodes = node_list[index[:4]]

colors = ["tab:red" if node in top_nodes else "tab:blue" for node in graph.nodes]

plt.figure()
nx.draw(graph, node_color=colors, node_size=20)
plt.show()
