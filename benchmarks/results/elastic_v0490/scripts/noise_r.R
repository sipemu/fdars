# Repeat-timing of the harness's R pairwise elastic op (r_runner.R run_elastic, pairwise_only).
args <- commandArgs(trailingOnly = TRUE)
m <- as.integer(args[1]); K <- as.integer(args[2]); lib <- if (length(args) >= 3) args[3] else NA
if (!is.na(lib)) .libPaths(c(lib, .libPaths()))
suppressPackageStartupMessages(library(fdasrvf))
df <- read.csv(sprintf('/home/simonm/projects/rust/fdars/benchmarks/data/elastic_n2_m%d.csv', m), check.names = FALSE)
d <- as.matrix(df[, -1L]); storage.mode(d) <- "double"; stopifnot(ncol(d) == m)
f1 <- as.numeric(d[1, ]); f2 <- as.numeric(d[2, ]); grid <- seq(0, 1, length.out = m)
fn <- function() pair_align_functions(f1, f2, grid, lambda = 0, pen = "roughness", method = "DP")
invisible(fn()); invisible(fn())
xs <- numeric(K)
for (k in seq_len(K)) { a <- Sys.time(); invisible(fn()); xs[k] <- as.numeric(Sys.time() - a, units = "secs") * 1e9 }
cat(jsonlite::toJSON(list(side = paste0("r_fdasrvf_", as.character(packageVersion("fdasrvf"))), m = m, samples_ns = xs), auto_unbox = TRUE, digits = NA), "\n")
