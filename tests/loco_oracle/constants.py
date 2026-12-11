"""Shared constants for the 5,200-sample LOCO cohort.

W-qt-loco reads these. It does not edit them. Block size is the number both
REGENIE ``--bsize`` and empiroar WGR ``--block-size`` are told. It is smaller
than the variant count on each chromosome so a block boundary exists.
"""

from __future__ import annotations

# Above REGENIE's binary step-1 threshold. Below 5,000 samples REGENIE
# forces leave-one-out and ignores --cv. Empiroar stays on 5-fold either way.
N_SAMPLES = 5200
N_CHROMOSOMES = 2
CHROMS = ("chr1", "chr2")
# Nominal. The checked-in tree is collision-free JC69, so the realised count
# can differ by a site or two. Refresh asserts it stays near this and that
# each chromosome has more sites than BLOCK_SIZE.
TARGET_VARIANTS = 20
# Not 1000. Smaller than the per-chromosome variant count.
BLOCK_SIZE = 10

# Phenotype model. Recorded, not an expected MLE.
INTERCEPT = 1.5
PLANTED_BETA = 0.8
COVARIATE_EFFECT = 0.35
# Logistic coefficient on the same ALT dosage. Not the expected MLE.
PLANTED_LOG_OR = 1.7
# Target case fraction. The realised count is recorded on the cohort.
TARGET_CASE_FRACTION = 0.15

CAUSAL_ROLE = "causal"
MISSING_ROLE = "missing"
# Label only. The simulation reference pass is what actually swaps a site;
# the projector does not rewrite dosages to invent one.
REFERENCE_SWAPPED_ROLE = "reference_swapped"

COVARIATE_NAME = "cov"
QUANTITATIVE_NAME = "qt"
BINARY_NAME = "bt"

SAMPLE_ID_PREFIX = "tsk_"
SAMPLE_ID_WIDTH = 6

# Seeds. Phenotype noise, the binary draw, and the genotype mask do not share one.
TREES_SEED = 20261004
MISSINGNESS_SEED = 0x4C4F_434F_4D49_5353
QUANTITATIVE_NOISE_SEED = 0x5154_4E4F_4953_4500
BINARY_DRAW_SEED = 0x4254_4452_4157_0001
COVARIATE_SEED = 0x434F_5641_5200_0001

# add_missingness draws a Bernoulli per genotype, so any positive rate masks
# every site. The refresh therefore runs the mask pass at a rate that is
# recorded, then keeps the injected calls on one non-causal site and restores
# the others. The surviving site is the one seeded-missingness site.
MISSINGNESS_VARIANT_RATE = 0.02
MISSINGNESS_SAMPLE_RATE = 0.0

# Alt-major fraction high enough that ~20 sites produce a swap. 0.01 would not.
ALT_MAJOR_FRACTION = 0.25
ALT_MAJOR_SEED = 0x4C4F_434F_414C_5400

FIXTURE_TREES_NAME = "cohort.trees"
MANIFEST_NAME = "cohort_manifest.json"
