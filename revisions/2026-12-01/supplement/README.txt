SUPPLEMENTARY NUMERICAL SOURCE AND DATA
Verified-data version 20261130-v2

Modeling Contaminant Migration and Retention under Transient Flow in Porous Media

This snapshot supplies the exact numerical source, scenario definitions, complete saved histories and data underlying all 20 manuscript figures and Tables 1-9. It extends version 20261130-v1 with the restored early/late profiles, pressure sections, retained fields and three-phase local histories. No PDE simulation was rerun for this restoration.

Scope: twelve primary scenarios and the supporting isotropic reference I. I has a production-mesh temporal check and an additional fixed-step spatial comparison; a finest-mesh temporal test was not performed. Verification is separate from physical validation. The optional sinusoidal formula in Appendix C is not a simulated case.

Tables: data/Table_S1_Input_and_Degradation.csv contains unrounded inlet components and phase losses; Table_S2_Phase_Fractions_Refinement.csv contains phase fractions and V-minus-B differences at all primary resolutions; Table_S3_Retained_Phase_Occupancy.csv contains occupancy at the saved times; Table_S4_Verification_Details.json records verification; Table_S5_Source_Histories.csv records designed sources. data/restored/Table_S6_Restored_Point_Values.csv supplies unrounded raw local concentrations and display ratios at 2 and 15 h. Integrated normalized amounts have units m^2 per unit transverse thickness. A particular dimensional solute concentration requires the common reference concentration.

Native fields: data/native/ contains the original float64 pressure, velocity and final B/V arrays. data/restored/restored_fields_profiles_histories.npz contains exact native 0-2 m slices for the additional field panels, profiles interpolated between interior nodes at the stated physical coordinates, and complete recorded local concentration histories. No retained-phase boundary value is inferred, and raw signed data are not clipped. The data provenance and original-to-current figure/equation coverage records are in data/restored/.

Saved-output reproduction (no PDE simulation):
  python verify_supplement.py
  python reproduce_results.py --output NEW_EMPTY_DIRECTORY
Install NumPy, Matplotlib and Pillow. This workflow checks file hashes, decodes saved histories, recomputes phase fractions and reproduces all 20 figure presentations. It does not import the production solver. PNG and PDF publication exports are supplied in the separate figure archive. Font and plotting-version differences can affect rendering.

Complete histories: all time points, fields, raw signed quantities and IEEE-754 bits are retained in NPZ files. For improved lossless compression, xor_bytes stores successive uint64 XOR values with the eight byte positions separated by field; names preserves the original column order. The loader transposes the bytes, applies numpy.bitwise_xor.accumulate along time, views the recovered patterns as float64, and reconstructs the original structured array. This is reversible bit manipulation, not floating-point differencing. All 39 decoded histories match the original structured arrays byte for byte. data/COLUMNAR_HISTORY_PROVENANCE.json records the checks, dimensions and hashes. Actual reference transport clocks for all three configurations remain in data/clocks/.

Simulation source: numerical_source/ contains the exact 35 as-verified files and production source manifest. The original launchers retain environment-specific execution and evidence guards; they are not a generic portable run command. Full trajectory reruns require the pinned Windows x86-64 Python/NumPy/SciPy/Numba/LLVM environment and the declared source/configuration/verification context, including a new execution record. The case definitions identify the physical parameters, source controls and accepted clocks. Copying source or reproducing plots does not independently qualify another runtime.

DATA_VERSION.json and SHA256SUMS.json identify this source/data snapshot. No matching public repository release identifier is claimed. The corresponding author retains the complete original simulation records.
