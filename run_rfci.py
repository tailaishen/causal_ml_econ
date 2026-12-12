# Run RFCI (Tetrad via py-tetrad) and save the raw Tetrad graph plus the LPCMCI-format graph.
# Usage: python -u run_rfci.py | tee rfci.log
import os
import time

import numpy as np
import pandas as pd
import pytetrad.tools.TetradSearch as ts

# settings (same as compare_3_models.ipynb)
tau_max = 3
alpha_rfci = 0.01

# load input
sub = pd.read_csv("data/fredmd_selected_clean.csv").drop(columns="sasdate")
core = sub.columns.tolist()

# run
start = time.time()
search = ts.TetradSearch(sub)
search.set_verbose(False)
search.use_fisher_z(alpha=alpha_rfci)   # Fisher-z test used by RFCI
search.set_time_lag(tau_max)            # Tetrad builds lagged data + temporal tiers
search.run_rfci()
tetrad_graph = search.get_java()
print(f"RFCI done in {time.time() - start:.0f}s")

# convert to LPCMCI format: Tetrad names lagged copies "VAR:lag", the current-time node has no suffix
LEFT = {"TAIL": "-", "ARROW": "<", "CIRCLE": "o"}
RIGHT = {"TAIL": "-", "ARROW": ">", "CIRCLE": "o"}


def split_name(name):
    var, _, lag = name.partition(":")
    return var, int(lag) if lag else 0


idx = {v: k for k, v in enumerate(core)}
graph = np.full((len(core), len(core), tau_max + 1), "", dtype="<U3")
for edge in tetrad_graph.getEdges():
    v1, l1 = split_name(str(edge.getNode1().getName()))
    v2, l2 = split_name(str(edge.getNode2().getName()))
    e1, e2 = str(edge.getEndpoint1().name()), str(edge.getEndpoint2().name())
    if l1 != 0 and l2 != 0:
        continue   # edges between two lagged copies repeat the links into time t
    if l1 == 0 and l2 == 0:   # same month: fill both mirrored entries
        graph[idx[v1], idx[v2], 0] = LEFT[e1] + "-" + RIGHT[e2]
        graph[idx[v2], idx[v1], 0] = LEFT[e2] + "-" + RIGHT[e1]
    else:   # lagged: put the past node on the left (cause side)
        if l1 == 0:
            v1, l1, e1, v2, l2, e2 = v2, l2, e2, v1, l1, e1
        if e2 == "TAIL":
            raise ValueError(f"edge points back in time: {edge}")
        graph[idx[v1], idx[v2], l1] = LEFT[e1] + "-" + RIGHT[e2]

# save (the Java graph can't be pickled, so keep Tetrad's text dump as the raw output;
# RFCI gives no edge strengths, so val_matrix is all zeros)
os.makedirs("results", exist_ok=True)
with open("results/rfci_tetrad_graph.txt", "w") as f:
    f.write(str(tetrad_graph.toString()))
np.savez("results/rfci_graph.npz", graph=graph, val_matrix=np.zeros(graph.shape), var_names=core)
print("saved results/rfci_tetrad_graph.txt and results/rfci_graph.npz")
