# NOFM: code and data

This package contains the code and data for the paper "NOFM (Neural Operator for Fatigue Mechanics): A Grain-Boundary-Length-Density-Informed Neural Operator for Zone-Resolved Fatigue Life Assessment of Offshore Mooring Chain Weldments" by Alejandro Fernández de Castro and Halid Can Yıldırım, Department of Civil and Architectural Engineering, Aarhus University. All calculated tables and Figures 1 and 3 to 8 can be produced with it. Figure 2 is drawn in LaTeX in the manuscript.

Contact: halid.yildirim@cae.au.dk

## Quick start

Python 3.12 or newer is needed. The results were calculated with Python 3.13. Abaqus is only needed if the finite-element models are run again.

```
pip install -r requirements.txt
python run_all.py --stored
```

This uses the trained networks in `results/networks` and takes a few minutes. Step 9 compares 27 values with those printed in the paper, and every line should end with `ok`. In order to train all networks again, run `python run_all.py` without the option. It takes about 1 to 1.5 h on one core.

## Folders

| Folder | Content |
|---|---|
| `nofm` | Python modules: weld zones and GBLD, stress intensity factors, growth law, link mesh, network, test data |
| `scripts` | Calculation steps, numbered in the order in which they are run |
| `data` | Finite-element results, coefficients and test data that are read by the scripts |
| `abaqus` | Input generators and extraction scripts for the two finite-element models |
| `results` | Networks, tables and figures of the paper |
| `raw_fields` | Finite-element fields, only needed for step 1, about 75 MB |

## Steps

| Script | What it does | Paper |
|---|---|---|
| `1_read_fields.py` | Reads `raw_fields` and writes the profiles in `data/link_model` and `data/weld_model` | Tables 6, 8 to 11 |
| `2_model_inputs.py` | Collects the stress profiles and zone fields in `data/model_inputs.json` | Sections 3.2 and 3.4 |
| `3_train_networks.py` | Trains seven networks on 251 load cases and ten zones | Tables 16, 19 and 20 |
| `4_leave_out.py` | Trains 15 networks with one stress range, diameter or mean load left out | Table 21 |
| `5_evaluate.py` | Zone lives, comparison with 29 tests, coverage | Tables 17, 18, 19, 22 and S1 |
| `6_propagation_study.py` | Reference lives and sensitivity | Tables 12 to 14 |
| `7_tables.py` | Writes all tables as csv files in `results/tables` | Tables 2, 6, 8 to 23 and S1, and Section 3.3 |
| `8_figures.py` | Draws the figures in `results/figures` | Figures 1 and 3 to 8 |
| `9_check.py` | Compares the results with the values in the paper | |
| `10_section_check.py` | Effect of the stress variation across the bar, of the tests with an uncertain steel grade and of the critical plane in the initiation check | Sections 3.3 and 3.4 and supplementary material |
| `11_sif_check.py` | Compares the stress intensity factors with the published finite-element values, the plate solution and a published example | Table S4 |
| `12_grain_values.py` | Replaces single adopted grain values by published ones and gives the growth-rate factor | Section 5.3 |
| `13_branch_inputs.py` | Effect of the plastic material data on the life from NOFM through the branch inputs, and share of the life with a stress ratio between 0 and 0.2 | Sections 2.2 and 3.4 |
| `14_monotonic_life.py` | Checks that the life from NOFM decreases with every step of 1 MPa in the stress range, 40 to 160 MPa | Section 4.5.1 |

Every script can be run alone from any folder, provided that the earlier steps have been run or the stored results are present. Steps 3 and 4 accept the names of single cases, so that the work can be divided between several processes, e.g. `python scripts/4_leave_out.py range_40 mean_12`.

The raw fields are limited to the load steps that are used in step 1.

Steps 1 and 10 read `raw_fields` and are not part of `run_all.py`. The stored profiles are already in `data`, and the result of step 10 is in `results/section_check.json`.

## Data

`data/model_inputs.json` holds the inputs of the crack-growth model: the elastic stress range on the weld plane divided by the nominal range, the residual stress of the 76, 114, 142 and 171 mm links in MPa, and the amplitudes in the ten weld zones per MPa of stress range. The depth is measured from the inner face of the link and divided by the diameter.

`data/full_scale_tests.csv` holds the 29 full-scale tests of R4 studless chain, taken from the compilation of Lone et al. (2023) and the sources given there. For the batch VIC-R4 only the ranges of diameter and mean load are known, and the life is then calculated for the end values. These tests are read in steps 5, 7 and 8 only. They are not used for training, and no parameter was fitted to them. `data/nd_batch_records.csv` lists all 76 mm records of the Noble Denton batch that are or may be of grade R4, and states which of them are used.

`data/neutron_diffraction_114mm.csv` holds the residual stresses measured by Zarandi and Skallerud (2020) in a 114 mm R4 link.

`data/sif_coefficients` holds the coefficients of the stress intensity factor solution by Aursand (2020), Mendeley Data, doi:10.17632/xx3zzj8xb2.1. They are unchanged and are distributed under the licence CC BY 4.0.

`data/weld_model/weld_140_base.json` to `weld_280_base.json` hold the results of the two-dimensional weld model at the governing point of every zone. The number in the file name is the maximum nominal stress in MPa, and the stress range is half of it.

The grain sizes, boundary fractions and misorientations in `nofm/weld_zones.py` are adopted reference values. Table 5 of the paper compares them with published values. They were not measured on the tested chains.

## Finite-element models

The analyses were made with Abaqus/Standard.

Weld model: run `abaqus/weld_2d/run_weld_2d.bat`. It makes eight analyses with the base mesh and two for the mesh study, and it extracts the results. The files `jobs/weld_*_base.json` belong in `data/weld_model`, and the three files `jobs/weld_280_*_fields.npz` belong in `raw_fields`.

Link model: run `python abaqus/link_3d/make_link_deck.py`, which writes the input files, and then `abaqus/link_3d/run_link_3d.bat`. The files `jobs/link_*_fields.npz` belong in `raw_fields`. The names of the runs are as follows.

| Run | Diameter | Purpose |
|---|---|---|
| D76_coarse_damped, D114, D142_coarse, D171 | 76 to 171 mm | Residual stress after proof loading, used in the calculations |
| D114_coarse, D171_coarse | 114 and 171 mm | Mesh study of the proof load |
| D171_coarse_damped | 171 mm | Effect of the automatic stabilisation |
| D76_standard, D171_standard | 76 and 171 mm | Proof load applied to the standard link shape, sensitivity case |
| D145_elastic, D145_elastic_coarse, D145_elastic_fine | 145 mm | Elastic stress range with three meshes |

The base mesh is used unless the name says otherwise. The runs for the residual stress start from an estimated shape before proof loading, which is given in `nofm/link_mesh.py`. The 76 mm link did not converge near the full proof load without stabilisation. The base-mesh runs with proof loading can take half a day or more on four cores.

After new analyses, run steps 1 and 2 and then `run_all.py`. The residual stress can be given for any number of diameters in `scripts/2_model_inputs.py`, and it is interpolated linearly between them.

## Points to note

- Lives are propagation lives from a crack depth of 1.0 mm to half the diameter. They do not include initiation, and half the diameter is not a failure criterion.
- The shape of the links before proof loading is not known and was estimated. The 114, 142 and 171 mm links end within 1 % of the standard shape, and the 76 mm link ends 1.7 % too long and 2.3 % too narrow. The row `standard_start_shape` in `table_14_sensitivity.csv` shows the result for links that are proof loaded from the standard shape.
- The lower limit of -5 for the effective stress ratio is a numerical assumption. It has a large effect in the neutron-data-anchored case, since the crack is then closed at the start in most of the tests. The results for limits of -2 and -10 are in `results/evaluation.json`.
- All random numbers have fixed seeds, and one thread is used. With the versions in `requirements.txt` the trainings were repeated with identical results. Other versions of numpy or another processor can change the last digits.

## Units

Stresses are in MPa, lengths in mm, stress intensity factors in MPa√m and growth rates in m/cycle. Mean loads are fractions of the minimum breaking load, MBL = 0.0274 d² (44 − 0.08 d) in kN with d in mm. The nominal stress is the chain load divided by the area of both legs of the link.

## References

Aursand, M. (2020). Data for: Mode I stress intensity factors for semi-elliptical fatigue cracks in curved round bars. Mendeley Data, doi:10.17632/xx3zzj8xb2.1.

The other references are given in full in the reference list of the paper.
