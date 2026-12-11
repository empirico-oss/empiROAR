# Show that SAIGE's leading-sample diagonal corruption is a heap-boundary /
# uninitialized-memory defect, not a modelling choice:
#
#   * the number of corrupted leading rows grows with the sample count N,
#   * the corrupted diagonal VALUE for a given sample changes with N,
#   * a second setgeno() in the same process segfaults ('invalid permissions').
#
# Build subsets first (Python, in the benchmark dir): re-pack the first `keep`
# samples of geno_fixed2k into sub<keep>.{bed,bim,fam}. Then:
#   source tools/saige/saige_env.sh
#   for p in sub200 sub501 sub1000 geno_fixed2k; do
#     "$SAIGE_ENV_PREFIX/bin/Rscript" saige_boundary_probe.R tmp/grm_compare/$p
#   done

suppressMessages(library(SAIGE))

args <- commandArgs(TRUE)
pref <- args[1]
bed <- paste0(pref, ".bed"); bim <- paste0(pref, ".bim"); fam <- paste0(pref, ".fam")
famdf <- read.table(fam, stringsAsFactors = FALSE); N <- nrow(famdf)

setminMAFforGRM(0.01)
setmaxMissingRateforGRM(0.15)
setgeno(bed, bim, fam, seq(1, N), rep(TRUE, N), 2, FALSE)
dk <- get_DiagofKin()
low <- which(dk < 0.6)
cat(sprintf("N=%d  corrupted rows: %s (n=%d)  diag[1:6]=%s\n",
            N, paste(head(low, 20), collapse = " "), length(low),
            paste(round(dk[1:6], 3), collapse = " ")))
