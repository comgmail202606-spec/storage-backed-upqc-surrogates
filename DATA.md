# Data guide

The associated archive, `10.5281/zenodo.22025601` at https://doi.org/10.5281/zenodo.22025601, contains 1,219 simulation-only MATLAB data files and their public metadata. It contains no field measurements, hardware-in-the-loop measurements, or personal data.

## Partitions

| Archive path | MAT files | Purpose |
|---|---:|---|
| `engineering_reference/train_base/` | 150 | Base training-design trajectories |
| `engineering_reference/train_shallow/` | 32 | Shallow-design learning-curve trajectories |
| `engineering_reference/resonance_grid/` | 33 | Resonance-grid engineering trajectories |
| `engineering_reference/final_test/` | 30 | Held-out engineering-reference trajectories |
| `multicontext_benchmark/development/` | 950 | Model development, calibration, and inspected assessment |
| `multicontext_benchmark/pilot/` | 24 | Parameter-actuation and signal-sensitivity diagnostic |
| **Total** | **1,219** | |

The four engineering-reference directories contain 245 MAT files in total.
The 950-file multicontext development partition contains 400 training, 100 validation, 250 calibration, and 200 development-assessment simulations. Configuration and event identities are disjoint across these roles. The pilot partition is diagnostic and is not a surrogate-accuracy test.

## Main MAT fields and units

| Field | Unit | Meaning |
|---|---|---|
| t | s | Recorded time from 0 to 0.2 s; 4,001 samples at 50 microseconds |
| v_pu | per unit | Protected-load voltage magnitude |
| v_dc | V | DC-link voltage |
| soc | % | Battery state of charge |
| v_src_pu | per unit | Source-voltage magnitude |
| sag_flag | binary | Sag-event indicator |
| int_flag | binary | Interruption-event indicator |
| theta or theta_event | mixed | Six event values in the order listed below |
| plant_context | mixed | Five context values in the order listed below |
| input_combined | mixed | Event vector followed by context vector |
| meta | mixed | Scenario identifiers, sampling settings, and integrity hashes |

The event vector is `[r_sag, t_sag, T_sag, r_int, t_int, T_int]`. Both `r_sag` and `r_int` are source-voltage ratios in per unit; onset times and durations are in seconds.

The context vector is `[p_scale, q_scale, zgrid_scale, soc0, cdc_scale]`. The active-load, reactive-load, grid-impedance, and DC-link-capacitance scale factors are dimensionless; `soc0` is the initial state of charge in percent. Multicontext files also record the corresponding active power in watts, reactive power in vars, grid resistance in ohms, grid inductance in henries, and DC-link capacitance in farads.

## Result evidence

The code repository at https://github.com/comgmail202606-spec/storage-backed-upqc-surrogates contains the frozen public tables and a deterministic validation/materialization utility. The released results retain B1, B2, B3, B4, and M. M is a nonselected comparison, and its inclusion prevents selective omission of an evaluated outcome.

## Scope and limitations

The archive samples a finite designed range around one reference simulator. It is not a representative sample of operating power systems and does not establish field performance, controller certification, causal effects, or coverage of every possible context shift. Development-assessment results were inspected during model assessment and are exploratory rather than independent confirmation.

The data are licensed under the Creative Commons Attribution 4.0 International License. Cite the dataset record and indicate any changes made to redistributed versions.
