# Golden values for GH #96 (quick 261216-gu6): vegan betadisper(type = "median").
# vegan 2.7.8 (permute). Run:
#   LD_LIBRARY_PATH=~/.cache/gsl/lib Rscript golden_permdisp_median.R
.libPaths(c("~/.cache/R-lib", .libPaths()))
suppressMessages({library(vegan); library(permute)})
set.seed(96)
f <- function(x) sprintf("%.17g", x)

# Deterministic points, identical to the Rust tests (Rust 0-based i -> R i).
pts <- function(n, labels, scale, shift, stratum = rep(0, n), sshift = 0) {
  X <- matrix(0, n, 3)
  for (i in 1:n) for (c in 1:3) {
    g <- labels[i]
    X[i, c] <- sin(0.37 * i * c + (c - 1)) * (1 + scale * g) + sshift * stratum[i]
  }
  X[, 1] <- X[, 1] + shift * labels
  X
}

disp_block <- function(name, D, g, perms = 9999) {
  bd <- betadisper(as.dist(D), factor(g), type = "median")
  pt <- permutest(bd, permutations = perms)
  av <- anova(bd)
  cat(name, "n_pos =", sum(bd$eig > 0), " n_neg =", sum(bd$eig < 0), "\n")
  cat(name, "betadisper z =", f(bd$distances), "\n")
  cat(name, "group.distances =", f(bd$group.distances), "\n")
  cat(name, "F =", f(pt$statistic), " p =", f(pt$tab[1, "Pr(>F)"]), " param p =", f(av[1, "Pr(>F)"]), "\n")
}

# Case D: Euclidean, 3 unbalanced groups.
gD <- c(0,1,2,0,1,2,0,1,0,1,0,2,0,2,1,0,1,2)
DD <- as.matrix(dist(pts(18, gD, 0.8, 0.3)))
disp_block("D", DD, gD)

# Case E: Manhattan (negative eigenvalues), 2 groups (7/11).
gE <- as.integer((1:18) %% 3 == 0 | (1:18) == 1)
DE <- as.matrix(dist(pts(18, gE, 0.0, 0.6), "manhattan"))
disp_block("E", DE, gE)

# Case G: strongly non-Euclidean: sqrt of Manhattan distances raised to 1.7
# (many negative eigenvalues), 3 groups with dispersion difference.
gG <- c(0,1,2,2,1,0,0,1,2,0,1,2,2,1,0,0,1,2,1,0)
DG <- as.matrix(dist(pts(20, gG, 0.6, 0.2), "manhattan"))^1.7
disp_block("G", DG, gG)
