# Driver for the minimal SAIGEmin build (see build_saige151_min.sh). Replicates
# the core of SAIGE's createSparseKinParallel (screen -> refineKin -> append
# get_DiagofKin diagonal) so we exercise the LATEST SAIGE C++ sparse-GRM path
# directly on a PLINK prefix. Writes <prefix>_151_diag.txt and _151_pairs.tsv.
#
# Usage:
#   R_LIBS_USER=<rlib> Rscript saige151_repro_driver.R <plink_prefix> [numRandomMarker]

suppressMessages({
  library(SAIGEmin, lib.loc = Sys.getenv("R_LIBS_USER"))
  library(RcppParallel)
})

args <- commandArgs(TRUE)
pref <- args[1]
nRand <- if (length(args) >= 2) as.integer(args[2]) else 2000L

famdf <- read.table(paste0(pref, ".fam"), stringsAsFactors = FALSE)
N <- nrow(famdf)

setThreadOptions(numThreads = 1)
setminMAFforGRM(0.01)
setmaxMissingRateforGRM(0.15)
setgeno(paste0(pref, ".bed"), paste0(pref, ".bim"), paste0(pref, ".fam"),
        seq(1, N), rep(TRUE, N), 2, FALSE)

M <- gettotalMarker()
freqVec <- getAlleleFreqVec()
MAFindex <- which(freqVec > 0 & freqVec < 1)
set.seed(1)
sub <- sample(MAFindex, size = min(nRand, length(MAFindex)), replace = FALSE)
setSubMarkerIndex(sub - 1)

# createSparseKinParallel core
setRelatednessCutoff(0.05)
Get_MultiMarkersBySample_StdGeno_Mat()
printComb(3)
findIndiceRelatedSample()
sk <- refineKin(0.05)
diagKin <- get_DiagofKin()

cat("N=", N, " M=", M, "\n")
cat("diag[1:8]:", paste(round(diagKin[1:8], 4), collapse = " "), "\n")
writeLines(as.character(diagKin), paste0(pref, "_151_diag.txt"))
df <- data.frame(i = sk$iIndex, j = sk$jIndex, v = sk$kinValue)
write.table(df, paste0(pref, "_151_pairs.tsv"), row.names = FALSE, quote = FALSE, sep = "\t")
cat("n offdiag pairs:", nrow(df), "\n")
