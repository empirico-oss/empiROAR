//! Called-dosage variance for the Level-0 genotype fit.
//!
//! REGENIE step 1 refuses a site whose called dosages have zero variance
//! ("SNP has low variance (=0)"). Empiroar excludes that site from the
//! ridge instead of aborting. An all-missing site is not this drop: there
//! is no called dosage to have variance. A site that is constant only after
//! mean imputation, while the called dosages vary, stays.

/// `ssq * n' == sum^2` over the called dosages. `n_called == 0` is not a drop.
pub(crate) fn called_sum_of_squares_is_zero_variance(n_called: usize, sum: u64, ssq: u64) -> bool {
    n_called > 0 && ssq * (n_called as u64) == sum * sum
}
