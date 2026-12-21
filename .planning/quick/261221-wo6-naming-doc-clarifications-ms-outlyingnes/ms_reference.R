.libPaths(c('~/.cache/R-lib', .libPaths()))
suppressMessages({library(fdaoutlier); library(robustbase)})
n <- 40; m <- 50; tt <- (0:(m-1))/(m-1)
state <- 12345
nextu <- function() { state <<- (16807 * state) %% 2147483647; state / 2147483647 }
X <- matrix(0, n, m)
for (i in 1:n) { u1 <- nextu(); u2 <- nextu(); a <- 0.3*sqrt(-2*log(u1))*cos(2*pi*u2)
  for (j in 1:m) X[i,j] <- sin(2*pi*tt[j]) + a + 0.2*(nextu() - 0.5) }
X[1,] <- sin(2*pi*tt) + 2.0
X[2,] <- -sin(2*pi*tt)
X[3,] <- sin(2*pi*tt) + 0.6*sin(12*pi*tt)
d <- dir_out(X, return_dir_matrix=TRUE)
MO <- d$mean_outlyingness; VO <- d$var_outlyingness*(m-1)/m
options(digits=17)
cat("X[1..3, 1..3] and X[40,50]:", X[4,1], X[4,2], X[40,50], "\n")
cat("MO:", sprintf("%.15e", MO[c(1,2,3,4,40)]), "\n")
cat("VO:", sprintf("%.15e", VO[c(1,2,3,4,40)]), "\n")
ms <- msplot(X, plot=FALSE); cat("msplot outliers:", ms$outliers, "\n")
mc <- covMcd(cbind(MO, VO), nsamp="best")
best <- sort(mc$best); cat("h:", length(best), "best:", best, "\n")
cat("raw center:", sprintf("%.15e", colMeans(cbind(MO,VO)[best,])), "\n")
S <- var(cbind(MO,VO)[best,]); cat("raw var:", sprintf("%.15e", S), " det:", det(S), "\n")
D <- mahalanobis(cbind(MO,VO), colMeans(cbind(MO,VO)[best,]), S)
cat("dist[1:4]:", sprintf("%.15e", D[1:4]), "\n")
# Hardin-Rocke with exact c
p <- 2; h <- floor((n+p+1)/2); alpha <- (n-h)/n; q <- qchisq(1-alpha, p)
ca <- (1-alpha)/pchisq(q, p+2); c2 <- -pchisq(q,p+2)/2; c3 <- -pchisq(q,p+4)/2; c4 <- 3*c3
b1 <- ca*(c3-c4)/(1-alpha); b2 <- 0.5 + ca/(1-alpha)*(c3 - q*(c2+(1-alpha)/2)/p)
v1 <- (1-alpha)*b1^2*(alpha*(ca*q/p-1)^2-1) - 2*c3*ca^2*(3*(b1-p*b2)^2+(p+2)*b2*(2*b1-p*b2))
v2 <- n*(b1*(b1-p*b2)*(1-alpha))^2*ca^2; v <- v1/v2; masy <- 2/(ca^2*v)
mm <- masy*exp(0.725-0.00663*p-0.078*log(n)); if (mm < p) mm <- masy
f1 <- ca*(mm-p+1)/(p*mm); fq <- qf(0.993, p, mm-p+1)
cat(sprintf("c=%.15e m=%.15e factor=%.15e fq=%.15e cutoff=%.15e\n", ca, mm, f1, fq, fq/f1))
cat("flag (S with h-1):", which(D > fq/f1), "\n")
# F2 closed form check
cat(sprintf("closed F: %.15e\n", (mm-1)/2*((1-0.993)^(-2/(mm-1))-1)))
cat("ranks VO of 1..3:", sapply(1:3, function(i) sum(VO > VO[i])+1), " |MO|:", sapply(1:3, function(i) sum(abs(MO)>abs(MO[i]))+1), " D:", sapply(1:3, function(i) sum(D>D[i])+1), "\n")
