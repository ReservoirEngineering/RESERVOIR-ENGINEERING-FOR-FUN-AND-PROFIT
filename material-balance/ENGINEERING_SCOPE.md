# MBE engineering scope, assumptions and equations

## 1. Dry gas volumetric p/z analysis (IMPLEMENTED)

Assumes constant reservoir pore volume, approximately constant temperature, single gas phase, no water influx or injection. Fit `y = intercept + slope*x` with `y=p/z` in psia, `x=Gp` in MMscf. Original gas in place = `-intercept/slope` MMscf (report in Bscf by dividing by 1,000). This is the performance estimate from production history, not a volumetric geometric estimate.

The code uses unconstrained least squares on the measured history (including zero cumulative production if provided). The initial `p_i/z_i` intercept should be compared against the fitted intercept; if a different convention is needed, implement a separately tested constrained-intercept fitting option.

## 2. Oil, no gas cap or influx (IMPLEMENTED as history analysis)

Conventional positive-producing-fluid convention, with no water or gas injection:

- `Rp = Gp/Np` (scf/STB; when Np > 0)
- `F = Np * (Bo + (Rp-Rs)*Bg) + Wp*Bw` (RB)
- `Eo = (Bo-Boi) + (Rsi-Rs)*Bg` (RB/STB)
- `F = N * Eo` -> `N=F/Eo` at each observed depletion state, when `Eo>0`
- Through-origin least-squares N estimate: `sum(Eo * F) / sum(Eo**2)`, with `F` in RB and `Eo` in RB/STB. `N` in STB.

**Not valid** with material gas-cap expansion, aquifer influx, rock/connate-water expansion or injection. A `p/z` gas regression is *not* the same model as oil depletion.

### Important practical checks
If initial observations have `Eo≈0` and `F≈0`, omit them from the fit; a nonzero F with Eo≈0 is inconsistent. A physically implausible negative F or Eo indicates incompatible inputs/assumptions. A negative free-gas withdrawal component may occur for some production/phase states and is not independently clipped; net F must remain physically meaningful.

## 3. Oil forward-depletion model (IMPLEMENTED, validated)

The generalized solver in `src/reservoir_toolkit/mbe/forward.py` forecasts cumulative oil and gas vs pressure for an oil reservoir with solution-gas drive plus approximate phase-relative-permeability GOR. At every step it checks:

`Vhc = (N-Np)*Bo(P) + [N*Rsi-Gp-(N-Np)*Rs(P)]*Bg(P)`

(Assumes no cap, no influx/injection, fixed hydrocarbon pore volume; gas volume term must use `Bg` in **RB/scf**.)

The gas inventory in brackets must remain nonnegative. `Bg` is RB/scf from the 0.00504 conversion. DAK is implemented from its published 11-coefficient reduced-pressure equation and tested at an independent benchmark state; Standing Pb/Rs/Bo correlations are tested for the reference case. Near-well produced GOR is approximate, uses the explicitly labeled legacy placeholder oil viscosity, and pressure-step convergence is tested. `time` forecast is NOT available solely from tank MBE.

The book's original `MBE.py` (replaced by this package; still in the GitHub history) used a 0.0282793 gas-FVF coefficient, which returns ft³/scf, so its numerical output below the bubble point is not a validation target for the RB/scf oil model. Its input `Pb_in` is now treated as optional validation only: the Standing bubble point computed from `Rsi` is authoritative, and a supplied value must agree within 2%.

## 4. Units

Gas-history input: `Gp` in MMscf (column key `gp_mmscf`); gas OGIP in MMscf/Bscf. Oil-history inputs: `Np` in STB, `Gp` in scf, `Wp` in STB, `Bo` and `Bw` in RB/STB, `Bg` in RB/scf, `Rs` in scf/STB, and `F` in RB. Temperatures and PVT correlations not computed in current active models.
