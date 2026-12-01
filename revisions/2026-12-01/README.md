# Revised numerical source and results

Version **v2026.12.01.1**, 1 December 2026, accompanies **Modeling Contaminant Migration and Retention under Transient Flow in Porous Media**.

This revision supersedes the 19 November deposit for the current manuscript. It contains the corrected effective-water-storage formulation, event-resolved active-threshold kinetics, the twelve primary scenarios and supporting isotropic reference, full 15-hour outputs, convergence and mass-accounting data, and all 21 figure presentations. No new PDE simulation was run for this repository deposit.

The additive profile update supplies Figure 21 and Table S7. The longitudinal section at y=0.4 m and transverse section at x=0.05 m use the same c/c0 reference (c0=0.01) and vertical scale for B, S and SM at 15 h. The lines are exact native-node cuts with no smoothing or clipping. SM uses a reconstructed inlet concentration that may exceed c0, so its matched-net-input comparison retains storage and source-history differences. The original 20 figures and all numerical trajectories are unchanged.

## Data and figures

- `supplement/`: exact verified-data snapshot **20261201-v3**, including unrounded Tables S1-S7, complete saved ledger histories, native figure data and saved-output reproduction scripts.
- `figures/`: Figures 1-21 in 300-600-dpi PNG and vector PDF.
- `simulation/`: the unchanged 35-file numerical source, its original source manifest, all 51 source-verification inputs previously missing from the submission ZIP, the independent production-source review, and numerical audit utilities.
- `RAW_DATA_FILE_MANIFEST.json`: checksums and sizes of full native snapshots, complete CSV histories, shared forcing, grids and actual transport clocks for all seven accepted run groups.
- `RUN_CONFIGURATIONS.json`: physical run identities, mesh levels, nominal steps and case roles. Physical parameters remain in `supplement/case_definitions/` and `simulation/reference_config.json`.

The complete native outputs are [release downloads](https://github.com/fayzievbm/2D_Solute_Transport/releases/tag/v2026.12.01); `RELEASE_ASSETS.json` identifies each ZIP and its SHA-256. Download the group(s) required, or use `fetch_results.py`. Each native ZIP includes `FILE_MANIFEST.json` and extracts below `raw_results/`. All arrays and histories are preserved byte for byte; there is no rounding, clipping or precision reduction. Intermediate recovery checkpoints and private manuscripts/correspondence are not part of this public scientific deposit.

## Reproduce the reported figures and tables

From this directory, in an environment with NumPy, Matplotlib and Pillow:

```text
python verify_revision.py
python supplement/verify_supplement.py
python supplement/reproduce_results.py --output local_reproductions/figures_and_tables
```

The output directory must be new. This workflow decodes the losslessly stored histories, checks their hashes and regenerates all 21 figures and the phase-fraction tables from saved data. It does not import or execute the PDE solver. All 39 encoded ledger histories preserve their original IEEE-754 bits. Font and plotting-version differences can affect figure rendering.

## Numerical source and simulation reruns

`simulation/solver_adi_kinetic_extension_v2/production_source_manifest.json` identifies the exact numerical implementation used for the archived results. The source was frozen before production; historical preparation-only flags in its metadata describe that freeze, rather than the status of the later completed calculations. The surrounding verification inputs are now supplied in their required relative locations, and `SOURCE_CONTEXT_SHA256.json` records their exact hashes. Do not edit these source or verification files to make a run pass.

Full trajectory reruns require the verified **Windows x86-64** numerical environment: CPython 3.12.14, NumPy 2.5.5, SciPy 1.18.1, Numba 0.68.1 and llvmlite 0.50.0. The pressure solver uses SciPy BDF internal interfaces and the kinetic implementation uses qualified floating-point contexts. Saved-output reproduction on another runtime does not qualify a new trajectory solver. `prepare_run.py` documents and prepares new, separate guarded reproduction jobs; it never replaces the archived results. Run one job at a time with the declared resources and keep all generated output in a new directory.

The original per-project numerical audit scripts are preserved for traceability. Some historical auditing and preservation tools assume the author's full local project. The portable `verify_revision.py` and saved-data reproduction are the supported independent file/figure verification steps in this deposit.

## Scope and interpretation

The primary study compares B, V, VM, S, SM, A0, P, UP, E1, E2, F1 and F2; I is supporting evidence with its stated verification limitation. A common reference concentration applies to dissolved and retained variables. Capacity normalization is used only for displaying retained concentrations. Integrated normalized inventories and supplied amounts are in m² per unit transverse thickness.

The dispersion comparisons change coefficient magnitudes and anisotropy as well as spatial variation. Matched net supply is distinct from identical gross input or identical source concentration. Desorption is internal transfer, whereas phase degradation removes parent solute. Numerical conservation and refinement checks are separate from calibration and observational validation. Optional sinusoidal forcing was not simulated.

## Citation

Cite the [figure/data update](https://github.com/fayzievbm/2D_Solute_Transport/releases/tag/v2026.12.01.1) and its exact commit together with verified-data version **20261201-v3**. `CITATION.cff` at the repository root supplies software/data citation metadata. No manuscript DOI or repository DOI is assigned by this deposit. The earlier root-level scientific files remain unchanged for historical traceability.

### Prepare a new trajectory run

In the pinned Windows environment, from this revision directory:

```text
python prepare_run.py --name repeat_reference_L2_dt2 --phase reference --level 2 --dt 2 --threads 4 --one-job-at-a-time
```

This only creates new job/request/resource records and validates them against the unchanged source and its existing independent source review; it does not start a solver. It prints a working directory and the exact guarded launch command. Run that command only when prepared for the computation. The production launcher checks the actual runtime, worker count and available RAM and refuses existing scientific outputs.

After that new reference finishes, prepare the reported controls with the same executable and worker count:

```text
python prepare_run.py --name repeat_controls_L2_dt2 --phase controls --level 2 --dt 2 --threads 4 --reference runs/adi_kinetic_extension_v1/repeat_reference_L2_dt2 --one-job-at-a-time
```

Again run the printed guarded launch command from `simulation/`. A downloaded historical reference is not substituted for the fresh reference required by the execution guards. The other primary configurations use level 1/step 2 s and level 2/step 4 s. The additional reference spatial check uses level 3/step 2 s. The new preparation helper changes no numerical kernels and makes no new source-review claim. Its preparation path was tested without constructing Model or Pressure or starting a trajectory.

To download and hash-check full saved outputs without running a solver:

```text
python fetch_results.py --group reference_L1_dt2_v1
python fetch_results.py --group all
```

The seven group ZIPs preserve 109 native data files, including 42 complete case snapshot archives and their complete histories. Downloaded files are checked against both archive and member hashes and are not allowed to replace a different existing file.
