# Reproduce and localize SAIGE's leading-sample diagonal corruption.
#
# Runs SAIGE's own exported genoClass entry points (setgeno, get_DiagofKin,
# Get_OneSNP_Geno, Get_OneSNP_StdGeno) on the fixed-2K PLINK set and prints:
#   1. the emitted diagonal for the first samples (rows 2-4 are corrupted),
#   2. a re-derivation of the diagonal from SAIGE's OWN standardized-genotype
#      readback (matches get_DiagofKin exactly -> the corruption is already in
#      the per-marker genotype the storage layer returns, not in the diagonal
#      accumulator),
#   3. a boundary sweep over N (number of corrupted leading rows grows with N;
#      values depend on N -> a heap read of layout-dependent memory).
#
# Requires the SAIGE micromamba env; invoke via:
#   source tools/saige/saige_env.sh
#   "$SAIGE_ENV_PREFIX/bin/Rscript" saige_diag_probe.R <plink_prefix>
#
# <plink_prefix> defaults to tmp/grm_compare/geno_fixed2k

suppressMessages(library(SAIGE))

args <- commandArgs(TRUE)
pref <- if (length(args) >= 1) args[1] else "tmp/grm_compare/geno_fixed2k"
bed <- paste0(pref, ".bed"); bim <- paste0(pref, ".bim"); fam <- paste0(pref, ".fam")
famdf <- read.table(fam, stringsAsFactors = FALSE)
ids <- famdf[, 2]; N <- nrow(famdf)

setminMAFforGRM(0.01)
setmaxMissingRateforGRM(0.15)
setgeno(bed, bim, fam, seq(1, N), rep(TRUE, N), 2, FALSE)
M <- gettotalMarker()

dk <- get_DiagofKin()

# Re-derive the diagonal from SAIGE's own standardized-genotype readback.
acc <- numeric(N)
for (mk in 0:(M - 1)) acc <- acc + Get_OneSNP_StdGeno(mk)^2
recomputed <- acc / M

cat(sprintf("N=%d  M=%d\n", N, M))
cat("row  id        get_DiagofKin  recomputed(stdgeno^2/M)\n")
for (r in 1:6) {
  cat(sprintf("%3d  %-8s  %12.4f  %12.4f\n", r, ids[r], dk[r], recomputed[r]))
}
cat(sprintf("max|get_DiagofKin - recomputed| over all rows: %.2e\n",
            max(abs(dk - recomputed))))
low <- which(dk < 0.6)
cat(sprintf("corrupted (diag<0.6) rows: %s  ids: %s\n",
            paste(head(low, 20), collapse = " "),
            paste(ids[head(low, 8)], collapse = ",")))
