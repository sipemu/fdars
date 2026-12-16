# Golden values for GH #88 (quick 261216-7c1).
# R energy 1.7.12, vegan 2.7.8 (permute). Run:
#   LD_LIBRARY_PATH=~/.cache/gsl/lib Rscript golden_energy_vegan.R
.libPaths(c("~/.cache/R-lib", .libPaths()))
suppressMessages({library(energy); library(vegan); library(permute)})
set.seed(2026)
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

energy_block <- function(name, D, g) {
  o <- order(g, seq_along(g))
  sizes <- as.vector(table(g))
  et <- eqdist.etest(as.dist(D[o, o]), sizes = sizes, distance = TRUE, R = 9999)
  ed <- as.matrix(edist(as.dist(D[o, o]), sizes = sizes, distance = TRUE))
  cat(name, "energy E =", f(et$statistic), " p =", f(et$p.value), "\n")
  cat(name, "edist upper =", f(ed[upper.tri(ed)]), "\n")
}

disp_block <- function(name, D, g, perms = 9999) {
  bd <- betadisper(as.dist(D), factor(g), type = "centroid")
  pt <- permutest(bd, permutations = perms)
  av <- anova(bd)
  cat(name, "betadisper z =", f(bd$distances), "\n")
  cat(name, "group.distances =", f(bd$group.distances), "\n")
  cat(name, "F =", f(pt$statistic), " p =", f(pt$tab[1, "Pr(>F)"]), " param p =", f(av[1, "Pr(>F)"]), "\n")
}

# Case D: Euclidean, 3 unbalanced groups, location + dispersion differences.
gD <- c(0,1,2,0,1,2,0,1,0,1,0,2,0,2,1,0,1,2)
XD <- pts(18, gD, 0.8, 0.3)
DD <- as.matrix(dist(XD))
energy_block("D", DD, gD); disp_block("D", DD, gD)

# Case E: Manhattan, 2 groups (7/11), location shift only.
gE <- as.integer((1:18) %% 3 == 0 | (1:18) == 1)
XE <- pts(18, gE, 0.0, 0.6)
DE <- as.matrix(dist(XE, "manhattan"))
energy_block("E", DE, gE); disp_block("E", DE, gE)

# Case F: stratified. 24 obs, 3 strata of 8 with strong stratum shift, group
# proportions differing across strata, small group effect (dispersion).
sF <- (0:23) %/% 8
gF <- c(0,0,0,0,0,0,1,1,  0,0,0,0,1,1,1,1,  0,0,1,1,1,1,1,1)
XF <- pts(24, gF, 0.3, 0.0, sF, 2.0)
DF <- as.matrix(dist(XF))
ctrl <- how(nperm = 9999, blocks = factor(sF))
ad <- adonis2(as.dist(DF) ~ factor(gF), permutations = ctrl)
cat("F adonis2 F =", f(ad$F[1]), " p =", f(ad[1, "Pr(>F)"]), "\n")
ad0 <- adonis2(as.dist(DF) ~ factor(gF), permutations = 9999)
cat("F adonis2 unstratified p =", f(ad0[1, "Pr(>F)"]), "\n")
bd <- betadisper(as.dist(DF), factor(gF), type = "centroid")
pt <- permutest(bd, permutations = how(nperm = 9999, blocks = factor(sF)))
cat("F permdisp F =", f(pt$statistic), " p =", f(pt$tab[1, "Pr(>F)"]), "\n")
# Stratified energy p-value: energy has no strata support -> manual loop over
# permute::shuffleSet with blocks, statistic from eqdist.e.
estat <- function(D, g) {
  o <- order(g, seq_along(g))
  eqdist.e(as.dist(D[o, o]), sizes = as.vector(table(g)), distance = TRUE)
}
E0 <- estat(DF, gF)
P <- shuffleSet(24, control = ctrl)
Es <- apply(P, 1, function(idx) estat(DF, gF[idx]))
cat("F energy E =", f(E0), " stratified p =", f((sum(Es >= E0 * (1 - 1e-12)) + 1) / (nrow(P) + 1)), "\n")
