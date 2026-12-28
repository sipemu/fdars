# Regression Methods -- References

This document maps each public regression function to the paper(s) that describe the underlying method.

## Scalar-on-Function (y ~ X(t))

| Function | Method | Reference |
|----------|--------|-----------|
| `fregre_lm` | FPC linear model: y = alpha + integral(beta(t) X(t)) dt | Ramsay & Silverman (2005), Ch. 12-13 |
| `fregre_pls` | PLS regression: y = alpha + integral(beta(t) (X(t) - mean(t))) dt, fitted by OLS on the PLS scores | Preda & Saporta (2005) |
| `fregre_l1` | L1 (median) robust via IRLS | Febrero-Bande & Oviedo de la Fuente (2012) |
| `fregre_huber` | Huber M-estimation via IRLS | Febrero-Bande & Oviedo de la Fuente (2012) |
| `fregre_np_mixed` | Nadaraya-Watson kernel regression with product kernels | Ferraty & Vieu (2006), Ch. 5 |
| `fregre_plm` | Partially linear model: linear effects of covariates, kernel estimate of the effect of the curve | Aneiros-Pérez & Vieu (2006) |
| `fregre_quantile` | Quantile regression on FPC scores, exact minimum of the check loss | Koenker & Bassett (1978); Koenker & d'Orey (1987) |
| `predict_fregre_quantile` | Predicted quantiles, optionally rearranged so that they do not cross | Chernozhukov et al. (2010) |
| `fregre_cox` | Cox regression for right-censored times on FPC scores; ties by Efron or Breslow; `ncomp` by cross-validated partial likelihood | Cox (1972); Efron (1977); Breslow (1974); Verweij & van Houwelingen (1993) |
| `predict_fregre_cox`, `predict_fregre_cox_survival` | Linear predictors and survival curves of new curves, exp(-H0(t) exp(eta)) | Breslow (1974) |
| `functional_logistic` | Logistic regression for binary outcomes | Ramsay & Silverman (2005), Ch. 14 |
| `fregre_lm_multi` | Multiple functional predictors: y = alpha + sum_k integral(beta_k(t) X_k(t)) dt | Ramsay & Silverman (2005), Ch. 15; Febrero-Bande & Oviedo de la Fuente (2012) |

## Function-on-Scalar (Y(t) ~ z)

| Function | Method | Reference |
|----------|--------|-----------|
| `fosr` | Penalized OLS: Y(t) = alpha(t) + Z beta(t) + eps(t) | Ramsay & Silverman (2005), Ch. 13 |
| `fosr_with_argvals` | `fosr` with the penalty ∫ β''(t)² dt on any grid | Green & Silverman (1994) |
| `fosr_fpc` | FPC-based FOSR | Ramsay & Silverman (2005) |
| `fosr_2d` | 2D tensor-product FOSR for surfaces | Wood (2006) |
| `fosr_2d_argvals_penalty` | `fosr_2d` with penalties that use the values of the grid | Wood (2006) |
| `fanova` | Functional ANOVA with permutation tests | Cuevas et al. (2004) |

## Function-on-Function (Y(s) ~ X(t))

| Function | Method | Reference |
|----------|--------|-----------|
| `fof_regression` | Double FPCA: Y-scores regressed on X-scores, beta(s,t) reconstructed | Ramsay & Silverman (2005), Ch. 16-17; Yao et al. (2005b) |
| `fof_cv` | K-fold CV for (ncomp_x, ncomp_y) selection via integrated MSE | Ivanescu et al. (2015) |

## Elastic Regression

| Function | Method | Reference |
|----------|--------|-----------|
| `elastic_regression` | Scalar-on-function with alignment: y = integral(q beta) dt | Tucker et al. (2014) |
| `elastic_pcr` | Principal component regression on elastic FPCA scores | Tucker et al. (2013); Tucker et al. (2014) |
| `elastic_logistic` | Logistic regression with alignment (Newton's method, L2 penalty on β) | Tucker et al. (2014) |
| `scalar_on_shape` | y = h(shape) + g(amplitude) + eps (ScoSh) | Srivastava & Klassen (2016), S10.3 |

## Classification (class ~ X(t))

| Function | Method | Reference |
|----------|--------|-----------|
| `fclassif_naive_bayes` | Naive Bayes on FPC scores with normal or kernel densities; bandwidth `bw.nrd0` of R | John & Langley (1995); Silverman (1986) |
| `fclassif_svm` | C-support vector machine on FPC scores, linear or radial kernel, one against one | Cortes & Vapnik (1995); Fan et al. (2005); Chang & Lin (2011) |

## Mixed Effects

| Function | Method | Reference |
|----------|--------|-----------|
| `fmm` | Functional additive mixed model: Y_ij(t) = mu(t) + X'beta(t) + b_i(t) + eps | Scheipl et al. (2015) |

## Cross-Validation

| Function | Method | Reference |
|----------|--------|-----------|
| `fregre_cv` | K-fold CV for ncomp selection in `fregre_lm` | -- |
| `fregre_lm_multi_cv` | K-fold CV for shared ncomp in multi-predictor regression | Febrero-Bande & Oviedo de la Fuente (2012) |
| `fof_cv` | K-fold CV for (ncomp_x, ncomp_y) in function-on-function | Ivanescu et al. (2015) |
| `model_selection_ncomp` | GCV/AIC/BIC model selection for `fregre_lm` | -- |
| `cv_fdata_with_metrics` | Generic K-fold + repeated CV with pluggable metrics | -- |

## FPCA / PLS Decomposition

| Function | Method | Reference |
|----------|--------|-----------|
| `fdata_to_pc_1d` | FPCA via weighted SVD (Simpson's integration weights) | Ramsay & Silverman (2005), Ch. 8 |
| `varimax_fpca` | Varimax rotation of the first k components under the integration weights, as `varmx.pca.fd` in the R package fda | Kaiser (1958); Ramsay & Silverman (2005), Ch. 8 |
| `fdata_to_pls_1d` | PLS for the L2 inner product via NIPALS: standard PLS on X * sqrt(w), w = integration weights, mapped back | Preda & Saporta (2005) |
| `ridge_regression_fit` | Ridge regression (requires `linalg` feature) | Hoerl & Kennard (1970) |

---

## Bibliography

- Aneiros-Pérez, G. & Vieu, P. (2006). Semi-functional partial linear regression. *Statistics & Probability Letters*, 76(11), 1102--1110. [doi:10.1016/j.spl.2005.12.007](https://doi.org/10.1016/j.spl.2005.12.007)
- Breslow, N. (1974). Covariance analysis of censored survival data. *Biometrics*, 30(1), 89--99. [doi:10.2307/2529620](https://doi.org/10.2307/2529620)
- Chang, C.-C. & Lin, C.-J. (2011). LIBSVM: A library for support vector machines. *ACM Transactions on Intelligent Systems and Technology*, 2(3), 27. [doi:10.1145/1961189.1961199](https://doi.org/10.1145/1961189.1961199)
- Chernozhukov, V., Fernández-Val, I. & Galichon, A. (2010). Quantile and probability curves without crossing. *Econometrica*, 78(3), 1093--1125. [doi:10.3982/ECTA7880](https://doi.org/10.3982/ECTA7880)
- Cortes, C. & Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273--297. [doi:10.1007/BF00994018](https://doi.org/10.1007/BF00994018)
- Cox, D. R. (1972). Regression models and life-tables. *Journal of the Royal Statistical Society, Series B*, 34(2), 187--202. [doi:10.1111/j.2517-6161.1972.tb00899.x](https://doi.org/10.1111/j.2517-6161.1972.tb00899.x)
- Cuevas, A., Febrero, M. & Fraiman, R. (2004). An ANOVA test for functional data. *Computational Statistics & Data Analysis*, 47(1), 111--122. [doi:10.1016/j.csda.2003.10.021](https://doi.org/10.1016/j.csda.2003.10.021)
- Efron, B. (1977). The efficiency of Cox's likelihood function for censored data. *Journal of the American Statistical Association*, 72(359), 557--565. [doi:10.1080/01621459.1977.10480613](https://doi.org/10.1080/01621459.1977.10480613)
- Fan, R.-E., Chen, P.-H. & Lin, C.-J. (2005). Working set selection using second order information for training support vector machines. *Journal of Machine Learning Research*, 6, 1889--1918.
- Febrero-Bande, M. & Oviedo de la Fuente, M. (2012). Statistical Computing in Functional Data Analysis: The R Package fda.usc. *Journal of Statistical Software*, 51(4), 1--28. [doi:10.18637/jss.v051.i04](https://doi.org/10.18637/jss.v051.i04)
- Ferraty, F. & Vieu, P. (2006). *Nonparametric Functional Data Analysis*. Springer. [doi:10.1007/0-387-36620-2](https://doi.org/10.1007/0-387-36620-2)
- Hoerl, A. E. & Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal problems. *Technometrics*, 12(1), 55--67. [doi:10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
- Green, P. J. & Silverman, B. W. (1994). *Nonparametric Regression and Generalized Linear Models: A Roughness Penalty Approach*. Chapman & Hall.
- Ivanescu, A. E., Staicu, A.-M., Scheipl, F. & Greven, S. (2015). Penalized function-on-function regression. *Computational Statistics*, 30(2), 539--568. [doi:10.1007/s00180-014-0548-4](https://doi.org/10.1007/s00180-014-0548-4)
- John, G. H. & Langley, P. (1995). Estimating continuous distributions in Bayesian classifiers. *Proceedings of the 11th Conference on Uncertainty in Artificial Intelligence*, 338--345.
- Kaiser, H. F. (1958). The varimax criterion for analytic rotation in factor analysis. *Psychometrika*, 23(3), 187--200. [doi:10.1007/BF02289233](https://doi.org/10.1007/BF02289233)
- Koenker, R. & Bassett, G. (1978). Regression quantiles. *Econometrica*, 46(1), 33--50. [doi:10.2307/1913643](https://doi.org/10.2307/1913643)
- Koenker, R. & d'Orey, V. (1987). Algorithm AS 229: Computing regression quantiles. *Applied Statistics*, 36(3), 383--393. [doi:10.2307/2347802](https://doi.org/10.2307/2347802)
- Koenker, R. & Machado, J. A. F. (1999). Goodness of fit and related inference processes for quantile regression. *Journal of the American Statistical Association*, 94(448), 1296--1310. [doi:10.1080/01621459.1999.10473882](https://doi.org/10.1080/01621459.1999.10473882)
- Preda, C. & Saporta, G. (2005). PLS regression on a stochastic process. *Computational Statistics & Data Analysis*, 48(1), 149--158. [doi:10.1016/j.csda.2003.10.003](https://doi.org/10.1016/j.csda.2003.10.003)
- Ramsay, J. O. & Silverman, B. W. (2005). *Functional Data Analysis*, 2nd ed. Springer. [doi:10.1007/b98888](https://doi.org/10.1007/b98888)
- Scheipl, F., Staicu, A.-M. & Greven, S. (2015). Functional additive mixed models. *Journal of Computational and Graphical Statistics*, 24(2), 477--501. [doi:10.1080/10618600.2014.901914](https://doi.org/10.1080/10618600.2014.901914)
- Silverman, B. W. (1986). *Density Estimation for Statistics and Data Analysis*. Chapman & Hall.
- Srivastava, A. & Klassen, E. P. (2016). *Functional and Shape Data Analysis*. Springer. [doi:10.1007/978-1-4939-4020-2](https://doi.org/10.1007/978-1-4939-4020-2)
- Tucker, J. D., Wu, W. & Srivastava, A. (2013). Generative models for functional data using phase and amplitude separation. *Computational Statistics & Data Analysis*, 61, 50--66. [doi:10.1016/j.csda.2012.11.015](https://doi.org/10.1016/j.csda.2012.11.015)
- Tucker, J. D., Wu, W. & Srivastava, A. (2014). Analysis of proteomics data: Bayesian alignment of functions. *Electronic Journal of Statistics*, 8(2), 1769--1797. [doi:10.1214/14-EJS937](https://doi.org/10.1214/14-EJS937)
- Verweij, P. J. M. & van Houwelingen, H. C. (1993). Cross-validation in survival analysis. *Statistics in Medicine*, 12(24), 2305--2314. [doi:10.1002/sim.4780122407](https://doi.org/10.1002/sim.4780122407)
- Wood, S. N. (2006). *Generalized Additive Models: An Introduction with R*. Chapman & Hall/CRC. [doi:10.1201/9781420010404](https://doi.org/10.1201/9781420010404)
- Yao, F., Muller, H.-G. & Wang, J.-L. (2005b). Functional linear regression analysis for longitudinal data. *Annals of Statistics*, 33(6), 2873--2903. [doi:10.1214/009053605000000660](https://doi.org/10.1214/009053605000000660)
