"""Perturbations (owner: Kiên). Used for BOTH training augmentation (Cường) and test sets.

Rule: never perturb mask tags ([PHONE], ...) or URLs. Split on them, perturb plain spans, rejoin.
"""
