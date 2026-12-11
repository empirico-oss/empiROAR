# Dosage analysis vs hard-call analysis of the same data

Imputed genotypes include uncertainty. Dosage analysis uses each sample's expected
alternate-allele count; hard-call analysis assigns a discrete genotype and treats
uncertain calls as missing. This page compares the two approaches in one simulated
cohort, using the same regression model.

empiROAR analyzes hard calls. During `convert`, `--hard-calls dosage` converts
dosages to hard calls; it does not enable dosage-based association testing.
The default distance threshold of 0.1 matches the rule used here. See
[Hard calls only](formats.md#hard-calls-only).

## The two analyses

- **Dosage analysis.** Each sample contributes its expected ALT dosage
  `d = P(het) + 2 * P(hom ALT)`.
- **Hard-call analysis.** A sample's call is the integer nearest `d` when `|d - round(d)| <= 0.1`.
  Otherwise the call is missing and that sample is excluded from the regression for that variant.

Both are additive linear regressions of each phenotype on the ALT allele with an intercept and no
covariates.

## The cohort

- 2000 samples and 100 biallelic variants, seed 1171, probabilities stored at 8 bits.
- Five minor allele frequency (MAF) ranges of 20 variants each.
- Each sample's simulated true ALT count `g` is observed as `y = g + sigma * z`, with `z` standard normal.
  The stored probabilities are the posterior `P(g | y)` under the variant's Hardy-Weinberg prior,
  so they are calibrated. `sigma` is set per bin and is larger at lower MAF (table below). The
  prior also makes homozygous-reference calls more likely for rare variants.
- Five quantitative phenotypes, `q1` to `q5`, generated from the true genotype counts. Each phenotype has 2
  causal variants per bin. Each causal variant explains 0.014641 of the phenotype's variance: the
  size at which a perfectly genotyped variant reaches p < 5e-08 with power one half at this sample
  size. Each bin therefore holds 10 causal tests and 90 null tests.

## Results

The first table summarizes genotype calls in each MAF range. A carrier has at
least one true ALT copy. The missing and miscalled columns are fractions:

- **Carriers missing:** carriers whose hard call is missing, divided by all carriers.
- **Carriers miscalled:** carriers assigned an incorrect genotype, divided by all carriers.
- **Called carriers miscalled:** incorrect calls divided by carriers with a nonmissing call.
- **Significant:** causal tests with p < 5e-08, shown as dosage / hard call.

| MAF bin | sigma | Dosage r² with truth | All samples missing | Carriers missing | Carriers miscalled | Called carriers miscalled | Significant |
|---|---|---|---|---|---|---|---|
| 0.01-0.02 | 0.4 | 0.4459 | 0.0537 | 0.6277 | 0.2433 | 0.6536 | 1 / 0 |
| 0.02-0.05 | 0.35 | 0.6606 | 0.0856 | 0.5369 | 0.0932 | 0.2011 | 0 / 0 |
| 0.05-0.10 | 0.3 | 0.8239 | 0.0931 | 0.3148 | 0.0446 | 0.0651 | 2 / 2 |
| 0.10-0.20 | 0.25 | 0.9319 | 0.0642 | 0.1319 | 0.0139 | 0.016 | 4 / 3 |
| 0.20-0.50 | 0.2 | 0.9866 | 0.0228 | 0.0277 | 0.0019 | 0.0019 | 3 / 3 |
| All | | 0.7698 | 0.0639 | 0.141 | 0.023 | 0.0268 | 10 / 8 |

The second table compares association statistics across causal tests. Each value
is a ratio of sums, with a bootstrap 95% interval in brackets.

- **Chi-square kept:** summed hard-call chi-square statistics divided by summed
  dosage chi-square statistics. This includes all causal tests; a test that cannot
  be estimated from hard calls contributes zero to the hard-call sum.
- **Beta ratios:** summed effect estimates compared with each other or with the
  simulated true effects. All three ratios use the same tests: those estimable
  from hard calls.
- **Tests:** the number included in the chi-square ratio / the number included
  in each beta ratio.

| MAF bin | Tests | Chi-square kept | Beta, hard call / dosage | Beta, dosage / true | Beta, hard call / true |
|---|---|---|---|---|---|
| 0.01-0.02 | 10 / 9 | 0.3269 [0.1652, 0.4636] | 1.0066 [0.7985, 1.1859] | 0.985 [0.7345, 1.242] | 0.9915 [0.6085, 1.3497] |
| 0.02-0.05 | 10 / 10 | 0.4894 [0.39, 0.6309] | 0.9297 [0.8248, 1.0512] | 0.9576 [0.8623, 1.0574] | 0.8904 [0.8052, 0.9795] |
| 0.05-0.10 | 10 / 10 | 0.7876 [0.707, 0.8545] | 0.955 [0.9146, 0.9907] | 0.8939 [0.7205, 1.0533] | 0.8537 [0.662, 1.0293] |
| 0.10-0.20 | 10 / 10 | 0.9066 [0.8424, 0.9691] | 0.9939 [0.9574, 1.0262] | 1.0409 [0.9572, 1.1288] | 1.0345 [0.9577, 1.1289] |
| 0.20-0.50 | 10 / 10 | 0.9911 [0.9664, 1.0224] | 1.0033 [0.9891, 1.0188] | 0.9488 [0.8743, 1.0174] | 0.9519 [0.8839, 1.0138] |
| All | 50 / 49 | 0.7569 [0.6754, 0.8285] | 0.9775 [0.9023, 1.0517] | 0.9665 [0.8688, 1.0668] | 0.9448 [0.8074, 1.0825] |

## What the numbers say

- **Hard calling loses evidence in the four bins with dosage r² at or below 0.9319.** In those
  bins, 0.01-0.02 through 0.10-0.20, the chi-square kept interval lies below 1. In the 0.20-0.50
  bin, dosage r² 0.9866, it includes 1 (0.9664 to 1.0224). The 0.10-0.20 upper bound, 0.9691, is
  near enough to 1 that the small-sample caveat under Limits applies to that exclusion. MAF and
  dosage r² move together here by the per-bin `sigma` design, so these bins do not separate the
  two. Over all 50
  causal tests the hard-call analysis keeps 0.7569 [0.6754, 0.8285] of the dosage analysis's
  chi-square. In the rarest bin the estimate is 0.3269, but its interval runs from 0.1652 to
  0.4636: below 1, but with substantial uncertainty about the size of the reduction.
- **One bin shows smaller effect estimates after hard calling.** The hard-call over dosage beta ratio is
  0.955 [0.9146, 0.9907] in the 0.05-0.10 bin, an interval that excludes 1. The 0.10-0.20 and
  0.20-0.50 intervals sit close around 1 (0.9574 to 1.0262 and 0.9891 to 1.0188). The 0.01-0.02
  interval (0.7985 to 1.1859, from 9 tests) and the 0.02-0.05 interval (0.8248 to 1.0512) are
  inconclusive: they neither show nor rule out shrinkage.
- **Comparison with the simulated true effects.** Pooled over the 49 estimable causal tests,
  the hard-call beta is 0.9448 of the simulated true effect and the dosage beta is 0.9665. The quotient of
  those two ratios is the hard call / dosage column, and its bootstrap resamples whole tests, so it
  is the paired comparison: pooled 0.9775 [0.9023, 1.0517], an interval that includes 1. By bin,
  the hard-call ratio is below the dosage ratio in 0.02-0.05, 0.05-0.10 and 0.10-0.20, and above it
  in 0.01-0.02 (0.9915 against 0.985) and 0.20-0.50 (0.9519 against 0.9488). The separate
  intervals for each method versus truth do not directly test the difference between methods.
- **In the rarest bin, many carriers are missing or miscalled.** The rule makes 62.77% of carriers
  missing, compared with 5.37% of all samples. Among carriers with a nonmissing call, 65.36% have
  an incorrect genotype (24.33% of all carriers). Both cost precision: a dropped carrier leaves the
  regression, and a miscalled carrier enters it with the wrong genotype. That bin's chi-square
  kept, 0.3269 [0.1652, 0.4636], is their combined cost. Its paired beta ratio, 1.0066
  [0.7985, 1.1859], is inconclusive: it neither shows nor rules out attenuation from the miscalls.
  The all-sample missing rate understates the carrier loss.
- **Some rare variants become untestable.** In the rarest bin, 1 causal test and 4 null tests could
  not be run on hard calls. Every carrier of that variant was either dropped or called homozygous reference, so
  its called genotypes were constant. The chi-square ratio counts those tests as 0, and the beta
  ratios leave them out.
- **Threshold crossings.** Of 50 causal tests, 10 reached p < 5e-08 in the dosage analysis and 8
  in the hard-call analysis: 2 crossed only with dosages and 0 only with hard calls. No null test
  crossed in either analysis (450 tests). With 10 causal tests per bin, the crossing counts are too
  small to compare bins; the intervals above carry the per-bin uncertainty.

## Limits

- One simulated cohort under one seed. The posteriors are calibrated by construction, which real
  imputation approximates but need not attain.
- `sigma` sets the dosage r² in each bin, and the gap at a given MAF depends on imputation quality
  there. Both dosage r² and MAF matter when interpreting the results.
- Each interval resamples 10 tests, or 9 for the rarest bin's hard-call beta ratios. A percentile
  bootstrap from so few tests is approximate and tends to be too narrow.
- 2000 samples, quantitative phenotypes, no covariates, additive model only.

## Where the numbers come from

The numerical results are recorded in
[`dosage_gap_by_maf.json`](https://github.com/empirico-oss/empiroar/blob/main/crates/empiroar/tests/fixtures/imputed_hard_call_oracle/dosage_gap_by_maf.json).
`uv run --script tests/gwas_field_oracle/refresh_imputed_comparison.py` rewrites it, together with the
checked-in `cohort.bgen` and the hard-call results in `expected_hard_call_glm.json`.

Both analyses used PLINK v2.0.0-a.7.4 with the commands below, run in the fixture directory.

**Dosage analysis:**

```bash
plink2 --bgen cohort.bgen ref-first --const-fid 0 --hard-call-threshold 0.1 --import-dosage-certainty 0 --threads 1 --make-pgen --out dosage
plink2 --pfile dosage --pheno pheno.txt --pheno-name q1 q2 q3 q4 q5 --glm omit-ref no-x-sex allow-no-covars cols=chrom,pos,ref,alt,a1freq,nobs,beta,se,tz,p,err --threads 1 --out dosage
```

**Hard-call analysis:**

```bash
plink2 --bgen cohort.bgen ref-first --const-fid 0 --hard-call-threshold 0.1 --import-dosage-certainty 0 --threads 1 --make-pgen erase-dosage --out hard_call
plink2 --pfile hard_call --pheno pheno.txt --pheno-name q1 q2 q3 q4 q5 --glm omit-ref no-x-sex allow-no-covars cols=chrom,pos,ref,alt,a1freq,nobs,beta,se,tz,p,err --threads 1 --out hard_call
```

**Hard-call validation:** `counted_alt.txt` names the ALT allele for each variant.

```bash
plink2 --pfile hard_call --export A --export-allele counted_alt.txt --threads 1 --out hard_call_calls
```
