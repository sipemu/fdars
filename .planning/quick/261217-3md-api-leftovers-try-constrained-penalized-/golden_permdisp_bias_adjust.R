# Golden values for GH #105 (quick 261217-3md): vegan betadisper(bias.adjust = TRUE),
# both type = "centroid" and type = "median". vegan 2.7.8 (permute). Run:
#   LD_LIBRARY_PATH=~/.cache/gsl/lib Rscript golden_permdisp_bias_adjust.R
# Same point sets / distance matrices as golden_permdisp_median.R (#96) and the
# Rust tests in fdars-core/src/inference/distance_tests_golden.rs.
.libPaths(c("~/.cache/R-lib", .libPaths()))
suppressMessages({library(vegan); library(permute)})
set.seed(105)
f <- function(x) sprintf("%.17g", x)

pts <- function(n, labels, scale, shift, stratum = rep(0, n), sshift = 0) {
  X <- matrix(0, n, 3)
  for (i in 1:n) for (c in 1:3) {
    g <- labels[i]
    X[i, c] <- sin(0.37 * i * c + (c - 1)) * (1 + scale * g) + sshift * stratum[i]
  }
  X[, 1] <- X[, 1] + shift * labels
  X
}

disp_block <- function(name, D, g, type, perms = 9999) {
  bd <- betadisper(as.dist(D), factor(g), type = type, bias.adjust = TRUE)
  pt <- permutest(bd, permutations = perms)
  av <- anova(bd)
  cat(name, type, "betadisper z =", f(bd$distances), "\n")
  cat(name, type, "group.distances =", f(bd$group.distances), "\n")
  cat(name, type, "F =", f(pt$statistic), " p =", f(pt$tab[1, "Pr(>F)"]), " param p =", f(av[1, "Pr(>F)"]), "\n")
}

gD <- c(0,1,2,0,1,2,0,1,0,1,0,2,0,2,1,0,1,2)
DD <- as.matrix(dist(pts(18, gD, 0.8, 0.3)))
gE <- as.integer((1:18) %% 3 == 0 | (1:18) == 1)
DE <- as.matrix(dist(pts(18, gE, 0.0, 0.6), "manhattan"))
gG <- c(0,1,2,2,1,0,0,1,2,0,1,2,2,1,0,0,1,2,1,0)
DG <- as.matrix(dist(pts(20, gG, 0.6, 0.2), "manhattan"))^1.7
for (type in c("centroid", "median")) {
  disp_block("D", DD, gD, type)
  disp_block("E", DE, gE, type)
  disp_block("G", DG, gG, type)
}
