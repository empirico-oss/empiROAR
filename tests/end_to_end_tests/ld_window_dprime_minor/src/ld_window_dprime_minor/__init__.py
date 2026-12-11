"""End-to-end validation of empiroar's signed D' window gates.

Covers ``empiroar ld --window-dprime-minor`` (minor-allele referenced) and
``--window-dprime-signed`` (ALT referenced), the two gates the sibling
``ld_window_or_filter`` oracle deliberately does not cover because they depend
on empiroar's per-locus minor/ALT sign convention.

The fixture isolates hand-designed allele-frequency configurations (both-ALT-
minor coupled, ALT-major/minor-repulsion, ref-allele-minor combos) so each gate
can be exercised on a pair whose expected behaviour is known a priori.
Allele frequencies are recomputed independently (NumPy) to QC that the real
pipeline picks the same minor allele at each locus.
"""
