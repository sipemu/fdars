#!/bin/bash
# one noise round: all sides, m=50 and m=200, K samples each, thread-pinned
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cd /home/simonm/projects/rust/fdars
tag=$1; K=${2:-30}
for m in 50 200; do
  echo "{\"round\":\"$tag\",\"load\":\"$(cut -d' ' -f1 /proc/loadavg)\"}"
  benchmarks/.venv/bin/python benchmarks/results/elastic_v0490/scripts/noise_py.py $m $K
  Rscript benchmarks/results/elastic_v0490/scripts/noise_r.R $m $K
  Rscript benchmarks/results/elastic_v0490/scripts/noise_r.R $m $K ~/.cache/R-lib
done
