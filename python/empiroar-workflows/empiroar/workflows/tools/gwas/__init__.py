"""The GWAS tool surface: handle, batching, and phenotype-batch sizing.

``gwas.py`` owns everything GWAS-specific the tool-agnostic registry
composes; ``sizing.py`` is the pure phenotype-batch sizing and C4
core-count walk that feeds the placement candidates.
"""
