# Repeat-timing of the harness's scikit-fda pairwise elastic op (python_runner.run_elastic,
# pairwise_only branch): identical call, identical fixture, per-sample timings.
import sys, time, json, numpy as np
sys.path.insert(0, '/home/simonm/projects/rust/fdars/benchmarks')
from python_runner import load_csv, _import_skfda
FDataGrid, _ = _import_skfda()
from skfda.preprocessing.registration import FisherRaoElasticRegistration
m = int(sys.argv[1]); K = int(sys.argv[2])
mat, n, mm = load_csv(f'/home/simonm/projects/rust/fdars/benchmarks/data/elastic_n2_m{m}.csv')
t = np.linspace(0, 1, m)
ref = FDataGrid(data_matrix=mat[[0]], grid_points=[t]); tgt = FDataGrid(data_matrix=mat[[1]], grid_points=[t])
def run():
    reg = FisherRaoElasticRegistration(template=ref, penalty=0.0); reg.fit_transform(tgt)
    return reg.warping_.data_matrix[0, :, 0]
run(); run()
xs = []
for _ in range(K):
    a = time.perf_counter_ns(); run(); xs.append(time.perf_counter_ns() - a)
print(json.dumps({"side": "python", "m": m, "samples_ns": xs}))
