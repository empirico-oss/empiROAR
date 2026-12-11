"""Hand-planted GWAS field oracle.

``cohort`` plants dosages and masks. ``plink`` writes the PLINK inputs and
reads PLINK output. ``expected`` writes the checked-in JSON. Tool modules are
imported by the runner that owns them; this package does not scan for them.
"""
