# Data sources

Everything in this directory was retrieved on 2026-12-31 from the public
sources listed below. Nothing was reconstructed from memory and no value was
adjusted. The tests in `tests/test_real_data.py` and the script
`examples/real_case.py` read only these files and run offline.

## 1. Measured temperatures of heated rods in a wind tunnel

Files: `tomanek_stutts_2021/75ss1.csv`, `75al1.csv`, `75cu1.csv` (unmodified
copies; SHA-256 checksums are recorded in `tomanek_stutts_2021/parameters.json`
and checked by the tests).

- Authors: Lauren B. Tomanek and Daniel S. Stutts, Missouri University of
  Science and Technology.
- Dataset: "Data on the Validation to Determine the Material Thermal
  Properties Estimation Via a One-Dimensional Transient Convection Model",
  Mendeley Data, version 1, published 15 November 2021,
  DOI 10.17632/sbcf36976g.1, https://data.mendeley.com/datasets/sbcf36976g/1
  (folder `Raw_Data`).
- Licence of the dataset: CC BY 4.0 (as stated on the dataset page).
- Describing article: L. B. Tomanek and D. S. Stutts, same title, Data in
  Brief 40 (2022) 107632, DOI 10.1016/j.dib.2021.107632, open access, CC BY 4.0
  (read at https://pmc.ncbi.nlm.nih.gov/articles/PMC8813594/).
- Content: columns `Time` [s], `TC1` ... `TC6` [K above ambient, "excess
  temperature"], `Power (1023 Max)` [PWM duty setting of the heater]. Sampling
  interval 0.2 s. File names: `75ss1` = SAE 304, nominal 75 degC boundary
  temperature, test 1, at a constant wind speed of 5 m/s; `al` = Al 6061-T6,
  `cu` = Cu 110 (H04).

`tomanek_stutts_2021/parameters.json` holds two kinds of transcribed values:

1. Experiment parameters (rod diameter 3.175 mm, model length 0.150 m,
   thermocouple positions, density and specific heat of each rod, air
   properties, ambient temperature 20.5 degC, wind speed 5 m/s). They are
   transcribed from the authors' analysis script `oneDkhEstimator.py`, release
   V1.0.0, https://github.com/lbtcn6/oneDkhEstimator (archived as
   DOI 10.5281/zenodo.5683312), MIT licence, "Copyright (c) 2021 S&T and the
   University of Missouri Board of Curators". The script itself is not
   redistributed here. The data article does not print these numbers; the
   script is the only place where they were found.
2. The authors' own estimates of `h` and `k` for the three runs (rows
   "Transient model" of `Temperature Results.xlsx` in the same Mendeley
   dataset, CC BY 4.0), rounded to four decimals.

Notes for users of these data:

- The script contains, commented out, a second list of thermocouple
  positions for the copper rod (0, 20.13, 29.66, 39.82, 50.19, 60.70 mm). The
  active list (0, 15, ..., 75 mm) is the one transcribed and used here.
- The script evaluates the Churchill-Bernstein correlation with the exponent
  of the last bracket written as -4/5; this package uses the standard form
  (+4/5). In the script the correlation only provides a starting value for a
  fit.

## 2. NIST curve fits of measured thermal conductivity

File: `nist_cryogenic_fits.json` (coefficients transcribed by hand from the
pages below).

- Publisher: National Institute of Standards and Technology (NIST), Cryogenic
  Technologies Group, "Cryogenic Material Properties" database.
- Pages:
  - "Material Properties: 304 Stainless (UNS S30400)",
    https://trc.nist.gov/cryogenics/materials/304Stainless/304Stainless_rev.htm
  - "Material Properties: 6061-T6 Aluminum (UNS A96061)",
    https://trc.nist.gov/cryogenics/materials/6061%20Aluminum/6061_T6Aluminum_rev.htm
  - "Material Properties: OFHC Copper (UNS C10100/C10200)" (revised
    02/03/2010), thermal conductivity for RRR = 50,
    https://trc.nist.gov/cryogenics/materials/OFHC%20Copper/OFHC_Copper_rev1.htm
- Content used: coefficients of the thermal-conductivity fits, data range
  4-300 K, stated curve-fit error relative to the data 2 % (304), 0.5 %
  (6061-T6), 2 % (copper, RRR = 50).
- Licence: work of a U.S. Government agency; only the fit coefficients are
  transcribed, with attribution.
- Caveat: the fits end at 300 K. They are evaluated here at 300 K for rods
  that were between about 294 K and 357 K, and the copper fit is for
  oxygen-free copper, not for the Cu 110 (electrolytic tough pitch) alloy of
  the experiment.

## 3. NAFEMS benchmark T4 (industry benchmark, not measured data)

File: `nafems_t4.json` (values transcribed by hand).

- Problem: two-dimensional heat transfer with convection; 0.6 m x 1.0 m body,
  k = 52 W/(m degC), bottom edge at 100 degC, left edge insulated, right and
  top edges convecting with h = 750 W/(m2 degC) to 0 degC; temperature wanted
  on the right edge 0.2 m above the bottom.
- Sources read:
  - Ansys Mechanical APDL Verification Manual, "Benchmark C6: 2D Heat
    Transfer With Convection" (geometry, properties, boundary conditions,
    location of the target point; cites J. Barlow and G. A. O. Davis,
    "Selected FE Benchmarks in Structural and Thermal Analysis", NAFEMS Rept.
    FEBSTA, Rev. 1, October 1986, Test No. T4 (modified)),
    https://ansyshelp.ansys.com/public/Views/Secured/corp/v261/en/ans_vm/Hlp_V_VMC6.html
  - Altair OptiStruct Verification Problems, "OS-V: 0120 Two-Dimensional Heat
    Transfer with Convection" (k = 52.0 W/m degC, h = 750.0 W/m2 degC,
    reference value 18.30 degC at point E),
    https://help.altair.com/hwsolvers/os/topics/solvers/os/nafems_test_problem_t4_r.htm
- Licence: vendor documentation, rights reserved by the publishers; only the
  problem definition and the reference value are transcribed, with citation.
- Not obtained: the original NAFEMS report, and any source stating the value
  18.25 degC that is often quoted for this benchmark. The target used in the
  tests is therefore the 18.3 degC printed in the pages above.
