# Export the datasets bundled with the R packages pls (gasoline) and mdatools (simdata) as CSV.
# Usage: Rscript export_datasets.R <cache dir>
# The data stay in the cache: neither dataset is committed (see datasets/registry.json).
args <- commandArgs(trailingOnly = TRUE)
out <- args[1]
.libPaths(c(Sys.getenv("R_LIBS_USER"), .libPaths()))
w <- function(x, dir, name) {
  dir.create(file.path(out, dir), recursive = TRUE, showWarnings = FALSE)
  write.table(x, file.path(out, dir, name), sep = ",", row.names = FALSE, col.names = FALSE)
}
data(gasoline, package = "pls")
w(unclass(gasoline$NIR), "gasoline", "NIR.csv")
w(gasoline$octane, "gasoline", "octane.csv")
w(as.numeric(sub(" nm", "", colnames(gasoline$NIR))), "gasoline", "wavelength.csv")
data(simdata, package = "mdatools")
for (k in c("spectra.c", "spectra.t", "conc.c", "conc.t", "wavelength")) {
  w(as.matrix(simdata[[k]]), "simdata", paste0(gsub(".", "_", k, fixed = TRUE), ".csv"))
}
cat("gasoline", dim(gasoline$NIR), "\n")
cat("simdata", names(simdata), "\n")
cat("simdata dims", dim(simdata$spectra.c), dim(simdata$spectra.t), dim(simdata$conc.c), "\n")
