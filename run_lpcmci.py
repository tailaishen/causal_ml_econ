# Run LPCMCI and save its raw results dict plus the graph and val_matrix.
# Usage: python -u run_lpcmci.py | tee lpcmci.log
import os
import pickle
import time

import numpy as np
import pandas as pd
from tigramite import data_processing as pp
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.lpcmci import LPCMCI

# settings (same as compare_3_models.ipynb)
tau_max = 3
alpha_lpcmci = 0.01

# load input
sub = pd.read_csv("data/fredmd_selected_clean.csv").drop(columns="sasdate")
core = sub.columns.tolist()

# run
start = time.time()
lpcmci = LPCMCI(dataframe=pp.DataFrame(sub.values, var_names=core, datatime=np.arange(len(sub))),
                cond_ind_test=ParCorr(significance="analytic"), verbosity=1)
results = lpcmci.run_lpcmci(tau_max=tau_max, pc_alpha=alpha_lpcmci)
print(f"LPCMCI done in {time.time() - start:.0f}s")

# save (results is already in LPCMCI format: graph, p_matrix, val_matrix)
os.makedirs("results", exist_ok=True)
with open("results/lpcmci_results.pkl", "wb") as f:
    pickle.dump(results, f)
np.savez("results/lpcmci_graph.npz", graph=results["graph"], val_matrix=results["val_matrix"], var_names=core)
print("saved results/lpcmci_results.pkl and results/lpcmci_graph.npz")
