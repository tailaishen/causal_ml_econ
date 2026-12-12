# Run DYNOTEARS and save the raw StructureModel plus the LPCMCI-format graph.
# Usage: python -u run_dynotears.py | tee dynotears.log
import os
import pickle
import time

import numpy as np
import pandas as pd
from causalcompass.algorithms.causalnex.structure.dynotears import from_pandas_dynamic

# settings (same as compare_3_models.ipynb)
tau_max = 3
lambda_w = 0.1
lambda_a = 0.1
wthre = 0.05

# load input
sub = pd.read_csv("data/fredmd_selected_clean.csv").drop(columns="sasdate")
core = sub.columns.tolist()

# run
start = time.time()
sm = from_pandas_dynamic(sub, p=tau_max, w_threshold=wthre,
                         lambda_w=lambda_w, lambda_a=lambda_a, max_iter=100, h_tol=1e-8)
print(f"DYNOTEARS done in {time.time() - start:.0f}s")

# convert to LPCMCI format: edges run "VAR_lagk" -> "VAR_lag0", every link is "-->"
idx = {v: k for k, v in enumerate(core)}
graph = np.full((len(core), len(core), tau_max + 1), "", dtype="<U3")
val = np.zeros((len(core), len(core), tau_max + 1))
for source, target, weight in sm.edges.data("weight"):
    vi, lag = source.rsplit("_lag", 1)
    i, j, lag = idx[vi], idx[target.rsplit("_lag", 1)[0]], int(lag)
    graph[i, j, lag], val[i, j, lag] = "-->", weight
    if lag == 0:   # same month: fill the mirrored entry
        graph[j, i, 0], val[j, i, 0] = "<--", weight

# save
os.makedirs("results", exist_ok=True)
with open("results/dynotears_sm.pkl", "wb") as f:
    pickle.dump(sm, f)
np.savez("results/dynotears_graph.npz", graph=graph, val_matrix=val, var_names=core)
print("saved results/dynotears_sm.pkl and results/dynotears_graph.npz")
