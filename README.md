# Two-dimensional reactive solute transport

Revised numerical source, verified results and figure data for **Modeling Contaminant Migration and Retention under Transient Flow in Porous Media**.

## Current manuscript revision

Use **[v2026.12.01.1](https://github.com/fayzievbm/2D_Solute_Transport/releases/tag/v2026.12.01.1)**, prepared on 1 December 2026, for the current manuscript. Start with the [revision guide](revisions/2026-12-01/README.md).

- [Exact numerical source and verification context](revisions/2026-12-01/simulation/)
- [Unrounded tables, saved histories and figure-reproduction code](revisions/2026-12-01/supplement/)
- [Figures 1-21 in PNG and PDF](revisions/2026-12-01/figures/)
- [Full native simulation outputs and checksums](https://github.com/fayzievbm/2D_Solute_Transport/releases/tag/v2026.12.01) for seven production and refinement groups
- [Run configurations](revisions/2026-12-01/RUN_CONFIGURATIONS.json) and [asset index](revisions/2026-12-01/RELEASE_ASSETS.json)

The revised formulation couples transient Darcy flow, effective mobile-water storage, conservative solute transport, event-resolved active retention, passive retention/desorption and phase-specific degradation. Controlled cases distinguish source loading from hydraulic, dispersion, reaction and timing responses. All twelve primary cases and the supporting isotropic reference are identified in the revision guide. These are idealized numerical comparisons; numerical verification does not establish field validation or remediation performance.

The additive update v2026.12.01.1 adds Figure 21 and Table S7: common-scale B/S/SM dissolved-concentration profiles at 15 h. It uses exact native-node cuts from the existing verified snapshots. The original 20 figures, all simulations and frozen numerical source remain unchanged.

## Earlier deposit

The files originally published on 19 November 2026 remain at their existing root-level paths. They describe the earlier model and four-case study and are preserved for traceability. They are superseded for the revised manuscript by the dated directory above. The [previous README](docs/README_before_revision_2026-12-01.md) records that earlier deposit; its old run commands and scenario counts do not describe the current revision.

## Citation and reproduction

Cite the current release and its exact commit, using [CITATION.cff](CITATION.cff). Verified manuscript data are version **20261201-v3**. No DOI is claimed here.

The [revision guide](revisions/2026-12-01/README.md) separates saved-output figure/table reproduction from full trajectory reruns in the pinned Windows numerical environment. Scientific originals were copied and hash-checked; no production simulation was rerun during this publication step. Private manuscripts, reviewer reports and response letters are not included.
