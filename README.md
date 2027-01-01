# fem-heat2d

A compact finite-element solver for two-dimensional heat conduction in
thermal-equipment components: heat-exchanger tube walls, fins, insulated
ducts, plates. It handles steady and transient problems, several materials
(for example a fouling or insulation layer), plane and axisymmetric geometry,
and gives heat rates, an energy balance and a closed-form thermal-stress
estimate for tube walls.

It is meant for engineers and students who need a quick, checkable design
calculation or a teaching example and do not have a commercial FEA licence at
hand. The code is a few hundred lines of NumPy/SciPy, every element integral
is written out in the docstrings, and every feature is tested against an
analytical solution.

## What it does

- Mesh of linear 3-node triangles. Structured generators for a rectangle
  (uniform or graded) and for an annulus or annulus sector (tube wall, with
  optional concentric material layers), each with named boundary groups. Any
  other triangulation can be passed in as node and element arrays.
- Steady `-div(k grad T) = q_gen` and transient
  `rho c dT/dt - div(k grad T) = q_gen`.
- Boundary conditions: prescribed temperature, prescribed heat flux,
  convection `h (T_inf - T)`, adiabatic by default. Values may be constants or
  functions of position. One scalar time function can scale the excitation in
  a transient run (heater ramp, measured surface-temperature history).
- Plane geometry with a thickness (default 1 m, i.e. results per metre depth)
  or axisymmetric (r, z) geometry.
- Sparse assembly, sparse direct solve. Theta scheme in time (backward Euler,
  Crank-Nicolson), consistent or lumped heat-capacity matrix.
- Post-processing: element heat-flux vectors, heat rate through each boundary
  group, energy-balance residual, minimum/maximum temperature, interpolation
  at arbitrary points, L2 error against a reference function.
- Thermal hoop, radial and axial stress in a tube wall from the radial
  temperature profile (closed-form thick-cylinder solution, not an FE stress
  solver).
- A small library of analytical solutions (`femheat2d.analytical`) and the
  Churchill-Bernstein cross-flow correlation (`femheat2d.correlations`).

## Install

Python 3.10 or newer, NumPy and SciPy.

```
git clone https://github.com/manamahmed07/fem-heat2d.git
cd fem-heat2d
pip install -e .            # solver only
pip install -e .[dev]       # plus pytest
pip install -e .[plot]      # plus matplotlib for the example plots
```

The tests and the examples also run from a plain checkout without
installation (`python -m pytest`, `python examples/<script>.py`).

## Quick start

Steady conduction through a tube wall with a fouling layer on the gas side:

```python
import numpy as np
from femheat2d import HeatModel, Material, annulus_mesh, surface_hoop_stress

# Tube 48 x 4 mm with a 0.5 mm fouling layer on the bore (region 0) inside steel (region 1)
mesh = annulus_mesh(r_i=0.0195, r_o=0.024, n_r=[4, 8], n_theta=144, interfaces=[0.020])
model = HeatModel(mesh, {0: Material(k=0.2), 1: Material(k=45.0)})
model.add_convection("inner", h=150.0, T_inf=450.0)    # hot gas
model.add_convection("outer", h=5000.0, T_inf=120.0)   # boiling fluid
result = model.solve_steady()

print(mesh)
print(f"heat rate per metre of tube : {result.heat_rate('inner'):.1f} W/m")
print(f"temperature range           : {result.T_min:.2f} .. {result.T_max:.2f} degC")
print(f"largest element heat flux   : {result.flux_magnitude().max() / 1e3:.2f} kW/m2")
balance = result.energy_balance()
print(f"energy balance residual     : {balance.residual:.2e} W/m (relative {balance.relative:.1e})")

r = np.hypot(*mesh.nodes.T)
T_bore, T_outer = result.T[np.isclose(r, 0.020)].mean(), result.T[np.isclose(r, 0.024)].mean()
s_i, s_o = surface_hoop_stress(0.020, 0.024, T_bore, T_outer, E=200e9, alpha=12e-6, nu=0.3)
print(f"metal wall temperatures     : {T_bore:.2f} (bore) / {T_outer:.2f} (outside) degC")
print(f"thermal hoop stress         : {s_i / 1e6:.2f} (bore) / {s_o / 1e6:.2f} (outside) MPa")
```

Output:

```
Mesh(n_nodes=1872, n_elements=3456, regions=[0, 1], boundaries=['inner', 'outer'])
heat rate per metre of tube : 4312.0 W/m
temperature range           : 125.72 .. 215.36 degC
largest element heat flux   : 35.08 kW/m2
energy balance residual     : -5.46e-11 W/m (relative 1.3e-14)
metal wall temperatures     : 128.50 (bore) / 125.72 (outside) degC
thermal hoop stress         : -5.05 (bore) / 4.48 (outside) MPa
```

The series-resistance formula gives 4312.0 W/m for this case.

Transient heating of a plate:

```python
from femheat2d import HeatModel, Material, rectangle_mesh

# 20 mm steel plate, initially at 20 degC, both faces suddenly exposed to 300 degC gas
mesh = rectangle_mesh(lx=0.020, ly=0.005, nx=40, ny=2)
model = HeatModel(mesh, Material(k=45.0, rho=7850.0, cp=480.0))
model.add_convection("left", h=400.0, T_inf=300.0)
model.add_convection("right", h=400.0, T_inf=300.0)
history = model.solve_transient(T0=20.0, dt=1.0, n_steps=300, theta=0.5, save_every=60)
centre = history.interpolate([[0.010, 0.0025]])[:, 0]
for t, T in zip(history.times, centre):
    print(f"t = {t:5.0f} s   mid-plane T = {T:6.1f} degC")
```

```
t =     0 s   mid-plane T =   20.0 degC
t =    60 s   mid-plane T =  147.0 degC
t =   120 s   mid-plane T =  217.6 degC
t =   180 s   mid-plane T =  255.6 degC
t =   240 s   mid-plane T =  276.1 degC
t =   300 s   mid-plane T =  287.1 degC
```

Sign convention: every heat rate returned by the package is positive when
heat flows **into** the body. Units are SI; temperatures may be in K or degC
as long as one scale is used throughout.

## Method

Governing equation and boundary conditions (`n` = outward normal):

```
rho c dT/dt - div(k grad T) = q_gen        in the domain
T = T_bar                                  prescribed temperature
-k grad T . n = -q_in                      prescribed heat flux into the body
-k grad T . n = h (T - T_inf)              convection
-k grad T . n = 0                          adiabatic (default)
```

Galerkin discretisation with linear triangles, `T = sum_j N_j T_j`:

```
M dT/dt + (K + H) T = f

K_ij = int k grad N_i . grad N_j w dA      M_ij = int rho c N_i N_j w dA
H_ij = int_conv h N_i N_j w ds
f_i  = int q_gen N_i w dA + int_flux q_in N_i w ds + int_conv h T_inf N_i w ds
```

with `w = thickness` for plane models and `w = 2 pi r` for axisymmetric
models. For a triangle with area `A` and `grad N_i = (b_i, c_i)/(2A)` the
conduction matrix is `K_e = k W/(4A) (b b^T + c c^T)`, where `W = thickness`
or `W = 2 pi r_c` (`r_c` = centroid radius; exact, because the gradients are
constant and `int r dA = r_c A`). All other element and edge integrals are
also evaluated in closed form; the formulas are in the docstrings of
`femheat2d/model.py`.

Time integration (theta scheme, `A = K + H`):

```
(M/dt + theta A) T^{n+1} = (M/dt - (1 - theta) A) T^n + f
```

`theta = 1` is backward Euler (first order, unconditionally stable),
`theta = 0.5` Crank-Nicolson (second order, unconditionally stable, weakly
damped for the highest mesh modes). The matrix is factorised once.

Heat rate through a boundary group: on flux and convection boundaries the
boundary condition is integrated; on prescribed-temperature boundaries the
nodal reactions `(K + H) T - f` are summed. With this definition the discrete
energy balance `sum(boundary heat rates) + generation = 0` holds to round-off
on any mesh, and the heat rate converges faster than a rate computed from
element gradients (which is also available, `HeatModel.heat_rate_from_gradient`).

Thermal stress (`femheat2d/stress.py`): for a long hollow cylinder with inner
radius `a`, outer radius `b`, a temperature that depends on radius only,
traction-free surfaces and zero net axial force,

```
sigma_r     = E alpha/(1-nu) [ (r^2-a^2)/(r^2 (b^2-a^2)) I(b) - I(r)/r^2 ]
sigma_theta = E alpha/(1-nu) [ (r^2+a^2)/(r^2 (b^2-a^2)) I(b) + I(r)/r^2 - T ]
sigma_z     = sigma_r + sigma_theta,        I(r) = int_a^r T rho d rho
```

For the steady logarithmic profile with `dT = T_i - T_o` and
`C = E alpha dT / (2 (1-nu) ln(b/a))` the hoop stress at the surfaces is

```
sigma_theta(a) = C [1 - 2 b^2/(b^2-a^2) ln(b/a)]     (compressive for a hot bore)
sigma_theta(b) = C [1 - 2 a^2/(b^2-a^2) ln(b/a)]     (tensile for a hot bore)
```

Assumptions: linear elasticity, constant `E`, `alpha`, `nu`, homogeneous wall,
no pressure load (superpose the Lame solution), location away from the tube
ends, axisymmetric temperature. `thermal_stress_from_profile` evaluates the
integral form for any radial profile, for example one sampled from an FE
result.

## Examples

`python examples/tube_wall_fouling.py` - tube 48 x 4 mm, gas at 450 degC and
150 W/m2K inside, boiling at 120 degC and 5000 W/m2K outside (assumed,
illustrative values):

```
Effect of a gas-side fouling layer (k = 0.2 W/m K)
 fouling      q_FE  q_series    diff      U_o   loss  T_bore  dT_wall  hoop_i  hoop_o
    [mm]     [W/m]     [W/m]     [%]  [W/m2K]    [%]  [degC]      [K]   [MPa]   [MPa]
    0.00    5997.1    5997.5  -0.008    120.5    0.0  131.82    3.866   -7.03    6.23
    0.10    5566.6    5567.0  -0.006    111.9    7.2  130.97    3.589   -6.53    5.78
    0.25    5022.3    5022.5  -0.004    100.9   16.3  129.90    3.238   -5.89    5.21
    0.50    4312.0    4312.0  -0.001     86.7   28.1  128.50    2.780   -5.05    4.48
    1.00    3345.8    3345.7   0.003     67.2   44.2  126.59    2.157   -3.92    3.47
    2.00    2279.8    2279.6   0.009     45.8   62.0  124.49    1.470   -2.67    2.37

Clean tube, outside coefficient reduced to 150 W/m2K over a crown arc
   arc      q_FE  T_metal,max  T_metal,min  circumf. dT
 [deg]     [W/m]       [degC]       [degC]          [K]
     0    5997.1       131.82       127.95         0.00
    30    5969.5       142.19       127.95        10.37
    60    5905.8       157.44       127.96        25.62
    90    5803.5       174.27       127.96        42.44
   180    5322.5       218.05       128.10        86.04
```

Half a millimetre of deposit removes 28 % of the duty in this gas-side
controlled case. The second table is a genuinely two-dimensional problem
(non-uniform film coefficient) for which there is no series-resistance
formula.

`python examples/fin_efficiency.py` - rectangular fin, 2D solution against
1D fin theory:

```
Fin efficiency, adiabatic tip: FE (2D) versus tanh(mL)/(mL)
      k        h        Bi      mL   eta_FE   eta_1D    diff
 [W/mK]  [W/m2K]       [-]     [-]      [-]      [-]     [%]
    180       10   0.00006   0.298   0.9714   0.9714   -0.00
    180       50   0.00028   0.667   0.8741   0.8742   -0.01
    180      200   0.00111   1.333   0.6524   0.6525   -0.02
    180     1000   0.00556   2.981   0.3334   0.3337   -0.09
    180     5000   0.02778   6.667   0.1494   0.1500   -0.41
     15       10   0.00067   1.033   0.7503   0.7504   -0.02
     15       50   0.00333   2.309   0.4243   0.4246   -0.06
     15      200   0.01333   4.619   0.2160   0.2165   -0.20
     15     1000   0.06667  10.328   0.0959   0.0968   -0.92
     15     5000   0.33333  23.094   0.0417   0.0433   -3.75

Convecting tip, k = 180.0 W/m K, h = 50.0 W/m2K (per metre of fin depth)
  FE heat rate at the base          :   338.374 W/m
  corrected length L_c = L + t/2    :   338.399 W/m  (-0.007 %)
```

The script also prints the centre-line temperature profile (within 0.005 K
of `cosh(m(L-x))/cosh(mL)` at `Bi = 2.8e-4`). The 1D theory over-predicts the
efficiency as the Biot number `h t/(2k)` grows.

`python examples/validation_summary.py` prints the table of the next section;
`python examples/real_case.py` produces the comparison with measurements.
With matplotlib installed the scripts also write plots to `examples/output/`.

## Validation

`python -m pytest` runs 88 tests in a few seconds. The table below is the
output of `examples/validation_summary.py`; each line repeats a comparison
that a test asserts. Mesh sizes are numbers of cells (each cell is two
triangles); for the cylinder they are radial x circumferential divisions.

```
benchmark                                                                      mesh    reference     computed      error
slab T0/convection: heat flux [W/m2]                                            7x3       888.89       888.89    0.0000%
slab T0/convection: T at x=L [degC]                                             7x3       55.556       55.556   -0.0000%
hollow cylinder, fixed T: q' [W/m]                                             4x32        46489        46680    0.4117%
hollow cylinder, fixed T: q' [W/m]                                             8x64        46489        46536    0.1027%
hollow cylinder, fixed T: q' [W/m]                                           16x128        46489        46501    0.0257%
hollow cylinder, convection both sides: q' [W/m]                               8x64       2216.6       2215.8   -0.0353%
slab, uniform generation: T_max - T_s [K] (right)                              16x2           50           50   -0.0000%
slab, uniform generation: T_max - T_s [K] (alternate)                          16x2           50       50.104    0.2081%
fin efficiency, adiabatic tip, Bi = 2.5e-4 [-]                                100x4      0.83324      0.83319   -0.0060%
transient slab, mid-plane theta, Fo=0.1 (backward Euler)            40x2, dFo=0.001      0.94931      0.94858   -0.0767%
transient slab, mid-plane theta, Fo=0.3 (backward Euler)            40x2, dFo=0.001       0.6068      0.60679   -0.0018%
transient slab, mid-plane theta, Fo=0.1 (backward Euler, lumped)    40x2, dFo=0.001      0.94931      0.94798   -0.1396%
transient slab, mid-plane theta, Fo=0.3 (backward Euler, lumped)    40x2, dFo=0.001       0.6068      0.60722    0.0686%
transient slab, mid-plane theta, Fo=0.1 (Crank-Nicolson)            40x2, dFo=0.001      0.94931       0.9493   -0.0001%
transient slab, mid-plane theta, Fo=0.3 (Crank-Nicolson)            40x2, dFo=0.001       0.6068      0.60628   -0.0865%
axisymmetric hollow cylinder: Q [W]                                            8x40       2324.4         2325    0.0223%
axisymmetric hollow sphere: Q [W]                                             16x64       376.99       377.28    0.0759%
transient cylinder, centre theta, Fo=0.1 (Crank-Nicolson)           40x2, dFo=0.001      0.84836      0.84863    0.0321%
transient cylinder, centre theta, Fo=0.3 (Crank-Nicolson)           40x2, dFo=0.001      0.28249      0.28252    0.0100%
hoop stress at bore from FE profile [MPa]                              40x16 sector       -388.7      -388.71    0.0036%
hoop stress at outer surface from FE profile [MPa]                     40x16 sector       297.02          297   -0.0047%

Laplace on the unit square, T = sin(pi x) on the top edge:
  L2 errors on 8x8, 16x16, 32x32 cells: 5.517e-03, 1.396e-03, 3.501e-04
  observed orders: 1.982, 1.995
Energy balance of the fin case: residual 2.46e-09 W (relative 7.4e-12)
```

Which test checks what:

| Benchmark | Reference solution | Test | Result |
|---|---|---|---|
| 1D slab, fixed temperature and convection | linear profile, `q = (T0 - T_inf)/(L/k + 1/h)` | `test_steady_plane.py::test_slab_fixed_temperature_and_convection_is_exact` | temperature, flux and heat rates agree to 1e-10 (relative) |
| Composite wall, two materials | series resistances | `test_steady_plane.py::test_composite_wall_series_resistance` | 1e-10 |
| Hollow cylinder, fixed temperatures | `T = T_i + (T_o - T_i) ln(r/r_i)/ln(r_o/r_i)`, `q' = 2 pi k (T_i - T_o)/ln(r_o/r_i)` | `test_cylinder.py::test_hollow_cylinder_fixed_temperatures_converges` | heat rate 0.41 %, 0.10 %, 0.026 % on three meshes (second order); temperature 2.2e-5 of the difference on 8 x 64 |
| Hollow cylinder, convection inside and outside | series resistances | `test_cylinder.py::test_hollow_cylinder_convection_both_sides` | 0.035 % on 8 x 64, second order |
| Two-layer tube (fouling + steel) | series resistances | `test_cylinder.py::test_two_layer_tube_with_fouling_layer` | 0.003 % on 10 x 96 |
| Laplace on the unit square | `T = sin(pi x) sinh(pi y)/sinh(pi)` | `test_steady_plane.py::test_laplace_unit_square_second_order_convergence` | L2 orders 1.98 and 2.00 |
| Slab with uniform heat generation | `T_max - T_s = q L^2/(2k)` | `test_steady_plane.py::test_slab_uniform_generation` | exact at the nodes with the default diagonal pattern; 0.21 % on 16 cells with the union-jack pattern, second order |
| Straight fin, adiabatic tip | `eta = tanh(mL)/(mL)`, `m = sqrt(2h/(k t))` | `test_steady_plane.py::test_straight_fin_adiabatic_tip` | 0.006 % at `Bi = 2.5e-4` |
| Transient slab, sudden surface temperature | Fourier series, mid-plane at `Fo = 0.1`, `0.3` | `test_transient.py::test_slab_sudden_surface_temperature_fourier_series` | at most 0.14 % for backward Euler and Crank-Nicolson, consistent and lumped |
| Stability of backward Euler | energy norm must not grow | `test_transient.py::test_backward_euler_is_unconditionally_stable` | holds for steps up to 1e6 times the explicit limit; an explicit run above its limit diverges |
| Transient to steady | steady solver | `test_transient.py::test_transient_reaches_the_steady_solution` | 1e-8 |
| Order in time | spatially discrete reference | `test_transient.py::test_temporal_convergence_orders` | 1.0 (backward Euler), 2.0 (Crank-Nicolson) |
| Time-varying excitation | slab with linearly rising surface temperature; lumped body with exponential ambient change | `test_transient.py::test_load_factor_*` | 1e-4 of `b L^2/alpha`; 2e-3 |
| Energy balance | `sum(Q_boundary) + Q_gen = 0` | `test_steady_plane.py::test_energy_balance_mixed_conditions_and_generation`; discrete form in time: `test_transient.py::test_discrete_energy_conservation` | round-off (relative residual below 1e-10) |
| Axisymmetric formulation | hollow cylinder, solid cylinder with generation, hollow sphere, Bessel-series transient | `test_axisymmetric.py` | heat rate 0.022 %; centre temperature 0.54 % on 16 x 32 cells; heat rate 0.076 %; centre temperature within 0.03 % (Crank-Nicolson) and 0.51 % (backward Euler) |
| Element integrals | 7-point quadrature | `test_elements.py` | 1e-12 |
| Thermal stress | equilibrium, compatibility, free surfaces, zero axial force, thin-wall limit | `test_stress.py` | closed form satisfies all of them; integral form agrees to 1e-5 |

## Test against real data

`tests/test_real_data.py` and `examples/real_case.py` compare the solver with
published material that was downloaded on 2026-12-31 and is stored in `data/`
(sources, licences and checksums in `data/SOURCES.md`). Nothing was tuned.

### Measured rod temperatures (Tomanek and Stutts)

Tomanek and Stutts (Mendeley Data, CC BY 4.0) heated 3.175 mm rods of
stainless steel 304, aluminium 6061-T6 and copper 110 at one end in a wind
tunnel at 5 m/s and recorded the temperature rise above ambient at six
thermocouples every 0.2 s. One run per material (nominal 75 degC, test 1) is
used here.

Model: axisymmetric (r, z) rod of radius 1.5875 mm; z = 0 is thermocouple 1,
whose measured history is imposed as the boundary temperature; convection on
the lateral surface; adiabatic far end at z = 0.150 m (the length used in the
authors' own model). Temperatures are read at the rod surface at the
thermocouple positions. Two parameter sets:

- **independent**: `k` from the NIST cryogenic-properties curve fits at 300 K
  (15.3, 155.3, 392.4 W/m K), `h` = 137.2 W/m2K from the Churchill-Bernstein
  correlation for a cylinder in cross-flow (Re = 1091, air properties as
  listed in the authors' script), density and specific heat as listed in the
  authors' script. Nothing is taken from the temperature records except the
  imposed thermocouple-1 history.
- **authors**: `k` and `h` as estimated by the experimenters from the same
  records with their one-dimensional model.

Output of `examples/real_case.py`:

```
   run                 material  k_NIST  h_corr  k_auth  h_auth
 75ss1  SAE 304 stainless steel    15.3   137.2    15.5   172.0
 75al1               Al 6061-T6   155.3   137.2   153.7   139.1
 75cu1             Cu 110 (H04)   392.4   137.2   376.7   163.1
  k in W/(m K), h in W/(m2 K); k_NIST at 300 K, h_corr Churchill-Bernstein

Steady temperature rise above ambient [K] at the thermocouples
  75ss1 (SAE 304 stainless steel), positions [mm]:    0.0    7.0   14.0   21.0   28.0   35.0
    measured           :  63.00  29.59  11.62   5.44   2.26   0.84
    FE, independent    :  63.00  29.87  14.22   6.76   3.22   1.53   rms diff 1.41 K (2.2 % of TC1)
    FE, authors        :  63.00  27.43  12.00   5.25   2.29   1.00   rms diff 0.99 K (1.6 % of TC1)
  75al1 (Al 6061-T6), positions [mm]:    0.0   10.0   20.0   30.0   40.0   50.0
    measured           :  62.23  45.32  32.04  23.07  16.75  10.84
    FE, independent    :  62.23  44.56  31.93  22.88  16.39  11.75   rms diff 0.56 K (0.9 % of TC1)
    FE, authors        :  62.23  44.38  31.66  22.59  16.12  11.51   rms diff 0.65 K (1.0 % of TC1)
  75cu1 (Cu 110 (H04)), positions [mm]:    0.0   15.0   30.0   45.0   60.0   75.0
    measured           :  54.95  37.21  28.44  18.20  14.59  10.22
    FE, independent    :  54.95  40.17  29.41  21.59  15.92  11.85   rms diff 2.27 K (4.1 % of TC1)
    FE, authors        :  54.95  38.74  27.35  19.34  13.72   9.81   rms diff 1.07 K (2.0 % of TC1)
  (TC1 is the imposed boundary value)

Transient, model driven by the measured TC1 history; difference to
the measured TC2-TC6 histories over the whole record
   run  duration   parameters  rms [K]  max [K]  rms/TC1
 75ss1      801s  independent     1.32     2.79     2.1%
 75ss1      801s      authors     0.95     2.36     1.5%
 75al1      302s  independent     0.54     1.02     0.9%
 75al1      302s      authors     0.62     1.07     1.0%
 75cu1      302s  independent     2.14     3.55     3.9%
 75cu1      302s      authors     1.02     1.66     1.9%

Numerical checks (75ss1, independent parameters)
  steady prediction, mesh halved    : max change 0.0016 K
  transient rms, time step halved   : 1.3151 K -> 1.3151 K
```

Discussion:

- With independent inputs the predicted temperatures differ from the measured
  ones by 0.5 to 2.3 K rms (0.9 to 4.1 % of the 55 to 63 K rise at
  thermocouple 1), over the whole transient as well as at steady state. The
  numerical error of the model is far smaller (0.002 K on mesh refinement), so
  the differences come from the inputs and from the experiment, not from the
  discretisation.
- For the steel and copper rods the model is too warm away from the heater.
  That is the signature of a film coefficient that is too low: the
  experimenters' own fit gives 172 and 163 W/m2K against 137 W/m2K from the
  correlation, a difference of 19 to 25 %, which is within the usual
  uncertainty of such correlations. For aluminium the two values agree within
  2 % and the prediction is within 1 K. The correlation value was not
  adjusted.
- The copper record is not a smooth decay: the ratio of successive
  thermocouple readings is 0.68, 0.76, 0.64, 0.80, 0.70, where a fin with
  equal spacing gives a nearly constant ratio. This points to thermocouple
  position or contact errors of the order of millimetres. The authors' script
  contains a second, commented-out position list for this rod; the active
  (nominal) list was used here. No model with smooth parameters can match
  these readings closely: even with the experimenters' own `h` and `k` the
  difference is 1.0 K rms, close to the standard error of 0.95 K that their
  spreadsheet reports for their fit of this run.
- Assumptions that were not verified: the NIST fits end at 300 K and were
  used for rods between about 294 and 357 K; the copper fit is for
  oxygen-free copper rather than Cu 110; radiation is neglected; `h` is taken
  uniform along and around the rod; the ambient temperature is constant; the
  thermocouples are assumed to read the surface temperature at their nominal
  positions (in the model the axis is at most 0.27 K warmer there); the far end is
  adiabatic at 0.150 m.
- What this comparison does not cover: absolute heat rates (the heater power
  was not measured in physical units) and strongly two-dimensional fields
  (the Biot number `h R/k` is 0.0006 to 0.018, so the rods are close to
  one-dimensional; the axisymmetric model and 1D fin theory agree within
  0.05 K for the aluminium rod).

### NAFEMS benchmark T4 (industry benchmark, not measured data)

Plate 0.6 m x 1.0 m, `k = 52 W/m K`, bottom edge at 100 degC, left edge
insulated, right and top edges convecting with `h = 750 W/m2K` to 0 degC.
Target: 18.3 degC on the right edge 0.2 m above the bottom (value printed in
the Ansys and Altair verification manuals; the figure of 18.25 degC often
quoted for the original NAFEMS report could not be confirmed from a source
that was fetched).

```
 cell size [m]   nodes  T [degC]  T/target
       0.10000      77    17.281    0.9443
       0.05000     273    18.005    0.9839
       0.02500    1025    18.194    0.9942
       0.01250    3969    18.239    0.9967
       0.00625   15617    18.250    0.9973
```

The solution converges monotonically to 18.25 degC, 0.27 % below the rounded
published target. On the coarse 0.1 m mesh linear triangles are 5.6 % low:
the boundary conditions are incompatible at the corner where the 100 degC
edge meets the convecting edge, so the gradients near the target point are
steep and a coarse mesh does not resolve them.

## Limitations

- Linear triangles only; second-order accuracy in temperature, first order in
  the element heat flux. Refine the mesh where gradients are steep and check
  mesh independence.
- Constant, isotropic properties per region: no temperature-dependent
  conductivity, no anisotropy, no phase change.
- No radiation boundary condition (a linearised coefficient can be added to
  `h`), no contact resistance between regions, no fluid flow.
- Boundary conditions are constant in time, except for one scalar time
  function that scales the whole excitation (`load_factor`). Independent
  time histories on different boundaries are not supported.
- The built-in generators make structured meshes of rectangles and annuli
  only. Other shapes need an external mesher; there is no mesh-file reader.
- Circles are represented by chords, which gives an `O(dtheta^2)` error in
  perimeter and heat rate (0.1 % with 64 divisions in the benchmark above).
- On structured meshes, strongly elongated triangles reduce accuracy in the
  axisymmetric formulation near adiabatic ends; keep the cell aspect ratio
  moderate. Pointwise accuracy on the axis `r = 0` is slightly below second
  order (0.54 % at the centre of a heat-generating cylinder on 16 x 32 cells).
- Crank-Nicolson can oscillate after a sudden change unless the time step is
  small; use backward Euler for robustness. Schemes with `theta < 0.5` are
  only conditionally stable.
- Direct sparse solver only (no iterative solver, no parallelism); the
  largest model run during development had 61953 nodes. Not intended for
  large production models.
- The thermal-stress functions are closed-form estimates for a homogeneous
  tube with an axisymmetric radial temperature profile. They do not apply to
  circumferentially non-uniform temperatures, tube ends, or layered walls
  with bonded layers, and the package contains no FE stress solver.
- The real-data comparison uses one experiment with nearly one-dimensional
  temperature fields; it is evidence for the conduction and convection terms,
  not a qualification of the code for a specific application.

## References

- F. P. Incropera, D. P. DeWitt, T. L. Bergman, A. S. Lavine, *Fundamentals
  of Heat and Mass Transfer*, 6th ed., Wiley, 2007.
- H. S. Carslaw, J. C. Jaeger, *Conduction of Heat in Solids*, 2nd ed.,
  Oxford University Press, 1959.
- O. C. Zienkiewicz, R. L. Taylor, J. Z. Zhu, *The Finite Element Method: Its
  Basis and Fundamentals*, 6th ed., Elsevier, 2005.
- R. W. Lewis, P. Nithiarasu, K. N. Seetharamu, *Fundamentals of the Finite
  Element Method for Heat and Fluid Flow*, Wiley, 2004.
- S. P. Timoshenko, J. N. Goodier, *Theory of Elasticity*, 3rd ed.,
  McGraw-Hill, 1970.
- B. A. Boley, J. H. Weiner, *Theory of Thermal Stresses*, Wiley, 1960.
- D. A. Dunavant, "High degree efficient symmetrical Gaussian quadrature
  rules for the triangle", *International Journal for Numerical Methods in
  Engineering* 21 (1985).
- S. W. Churchill, M. Bernstein, "A correlating equation for forced
  convection from gases and liquids to a circular cylinder in crossflow",
  *Journal of Heat Transfer* 99 (1977).
- L. B. Tomanek, D. S. Stutts, "Data on the validation to determine the
  material thermal properties estimation via a one-dimensional transient
  convection model", *Data in Brief* 40 (2022) 107632,
  doi:10.1016/j.dib.2021.107632; dataset doi:10.17632/sbcf36976g.1.
- NIST Cryogenic Technologies Group, *Cryogenic Material Properties*
  (304 stainless, 6061-T6 aluminum, OFHC copper), https://trc.nist.gov/cryogenics/materials/materialproperties.htm
- NAFEMS benchmark T4 as documented in the Ansys Mechanical APDL Verification
  Manual (Benchmark C6) and the Altair OptiStruct verification problems
  (OS-V: 0120); URLs in `data/SOURCES.md`.

## Licence and citation

MIT licence, see `LICENSE`. Citation metadata is in `CITATION.cff`. The files
under `data/` keep the licences of their sources (`data/SOURCES.md`).
