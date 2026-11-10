# Run the open R implementations as black boxes and write their outputs as CSV.
#
# Usage: Rscript compare.R <workdir>
# <workdir> holds Xcal.csv, Ycal.csv (optional), Xtest.csv and settings.csv (key,value).
# Outputs go to <workdir>/r/. Only documented functions of pls and mdatools are called; their
# code is not read or translated (docs/decisions.md, D-003).
#
# Array outputs with components are written component-major: column (a - 1) * m + r holds
# component count a and response r.

args <- commandArgs(trailingOnly = TRUE)
wd <- args[1]
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
suppressMessages({
  library(pls)
  library(mdatools)
})

rd <- function(name) as.matrix(read.csv(file.path(wd, name), header = FALSE))
settings <- read.csv(file.path(wd, "settings.csv"), header = FALSE, stringsAsFactors = FALSE)
opt <- setNames(as.list(settings[[2]]), settings[[1]])
num <- function(k) as.numeric(opt[[k]])
out <- file.path(wd, "r")
dir.create(out, showWarnings = FALSE)
w <- function(x, name) {
  write.table(x, file.path(out, name), sep = ",", row.names = FALSE, col.names = FALSE)
}
flat <- function(a) {
  # [n, m, A] array -> n x (A * m), component-major
  d <- dim(a)
  matrix(aperm(a, c(1, 2, 3)), nrow = d[1], ncol = d[2] * d[3])
}

Xcal <- rd("Xcal.csv")
Xtest <- rd("Xtest.csv")
has_y <- file.exists(file.path(wd, "Ycal.csv"))
colnames(Xcal) <- colnames(Xtest) <- paste0("v", seq_len(ncol(Xcal)))
w(as.character(packageVersion("pls")), "version_pls.csv")
w(as.character(packageVersion("mdatools")), "version_mdatools.csv")

if (has_y) {
  Ycal <- rd("Ycal.csv")
  A <- num("ncomp")
  d <- data.frame(Y = I(Ycal), X = I(Xcal))
  dt <- data.frame(X = I(Xtest))
  for (method in c("kernelpls", "oscorespls", "simpls")) {
    m <- plsr(Y ~ X, ncomp = A, data = d, method = method, scale = FALSE)
    w(flat(coef(m, ncomp = 1:A)), paste0("coef_", method, ".csv"))
    w(flat(predict(m, newdata = dt, ncomp = 1:A)), paste0("pred_", method, ".csv"))
  }
  m <- pcr(Y ~ X, ncomp = A, data = d, scale = FALSE)
  w(flat(coef(m, ncomp = 1:A)), "coef_pcr.csv")
  w(flat(predict(m, newdata = dt, ncomp = 1:A)), "pred_pcr.csv")

  k <- num("cv_k")
  for (type in c("consecutive", "interleaved")) {
    seg <- cvsegments(nrow(Xcal), k, type = type)
    w(do.call(rbind, lapply(seq_along(seg), function(s) cbind(seg[[s]], s))), paste0("segments_", type, ".csv"))
    m <- plsr(Y ~ X, ncomp = A, data = d, method = "oscorespls", scale = FALSE,
              validation = "CV", segments = seg)
    w(t(RMSEP(m, estimate = "CV", intercept = FALSE)$val[1, , ]), paste0("rmsecv_pls_", type, ".csv"))
    w(flat(m$validation$pred), paste0("cvpred_pls_", type, ".csv"))
    m <- pcr(Y ~ X, ncomp = A, data = d, scale = FALSE, validation = "CV", segments = seg)
    w(t(RMSEP(m, estimate = "CV", intercept = FALSE)$val[1, , ]), paste0("rmsecv_pcr_", type, ".csv"))
  }
  if (num("loo") == 1) {
    m <- plsr(Y ~ X, ncomp = A, data = d, method = "kernelpls", scale = FALSE, validation = "LOO")
    w(t(RMSEP(m, estimate = "CV", intercept = TRUE)$val[1, , ]), "rmsecv_pls_loo.csv")
  }

  p <- mdatools::pls(Xcal, Ycal, ncomp = A, center = TRUE, scale = FALSE, cv = NULL)
  w(vipscores(p, ncomp = A), "vip_mdatools.csv")
}

Xm <- msc(Xcal)
w(unclass(Xm), "msc_cal.csv")
w(unclass(msc(Xtest, reference = attr(Xm, "reference"))), "msc_test.csv")

Ap <- num("pca_ncomp")
for (lt in c("jm", "chisq", "ddmoments")) {
  m <- mdatools::pca(Xcal, ncomp = Ap, center = TRUE, scale = FALSE, lim.type = lt, alpha = 0.05)
  w(rbind(m$T2lim[1, ], m$Qlim[1, ]), paste0("limits_", lt, ".csv"))
  w(rbind(m$T2lim, m$Qlim), paste0("limits_full_", lt, ".csv"))
  if (lt == "jm") {
    r <- predict(m, Xtest)
    w(m$res$cal$T2, "pca_T2_cal.csv")
    w(m$res$cal$Q, "pca_Q_cal.csv")
    w(r$T2, "pca_T2_test.csv")
    w(r$Q, "pca_Q_test.csv")
    w(m$eigenvals, "pca_eigenvals.csv")
  }
}
cat("done\n")
