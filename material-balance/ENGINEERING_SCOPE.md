# Material balance: equations, assumptions and units

Field units throughout: psia, degF, STB, scf, RB, RB/STB, RB/scf, scf/STB, 1/psi, cp.

## 1. General oil material balance (matbal.py, forc.py, matbal_synthetic.py)

Underground withdrawal and expansion terms, with the initial state (pressure p_i) as reference:

- F = Np [Bo + (Rp - Rs) Bg] + Wp Bw, with Rp = Gp/Np (RB)
- Eo = (Bo - Boi) + (Rsi - Rs) Bg, oil and its dissolved gas (RB/STB)
- Eg = Boi (Bg/Bgi - 1), gas cap (RB/STB)
- Efw = Boi (cw Swi + cf)/(1 - Swi) (p_i - p), connate water and pore volume (RB/STB)

and F = N [Eo + m Eg + (1 + m) Efw] + We Bw. m is the ratio of the initial gas cap reservoir volume to the initial oil zone reservoir volume, so the free gas in the cap is G = m N Boi/Bgi scf.

Eo contains the liberated-gas term, so the same equation holds above and below the bubble point. Above it Rs = Rsi and Eo reduces to Bo - Boi.

## 2. History analysis (matbal.py)

No water influx term (We = 0). The Campbell plot of F/Et versus Np checks that assumption: it should be flat. A rising trend means water influx, and N is then overstated.

| Initial state | Model | Fit |
|---|---|---|
| Undersaturated, p_i > Pb + 25 psi | F = N (Eo + Efw); m = 0, since a gas cap cannot exist | N = Σ(F Et)/Σ(Et²), through the origin |
| Saturated, m given | F = N [Eo + m Eg + (1 + m) Efw] | through the origin |
| Saturated, m unknown | F = N (Eo + Efw) + (m N)(Eg + Efw) | two-variable least squares, no intercept |

The classic Havlena-Odeh plot of F/(Eo + Efw) versus (Eg + Efw)/(Eo + Efw) is drawn for the last case (intercept N, slope m N). The fit itself uses the two-variable form, which does not divide by the small early values of Eo.

**N and m together.** They can be separated only if Eg/Eo changes over the history. For many oils it stays nearly constant, so a large gas cap with a small oil zone fits as well as the reverse. matbal.py reports the case as not resolvable when Eg/Eo varies by less than 25%, the standard error of N exceeds 15%, or the fit gives N < 0 or m < 0. It then prints N for m from 0 to 2. m should then come from geology and logs.

Pressures are average reservoir pressures at survey dates. Production rates are averages over the period ending at each date. Cumulative production is integrated from the rates and interpolated to the survey dates.

## 3. Forecast (forc.py)

Closed oil reservoir, solution-gas drive: no gas cap, aquifer or injection. N is volumetric, N = 7758 A h phi (1 - Swi)/Boi.

- Above Pb: Np Bo = N (Bo - Boi + Efw), Gp = Rsi Np.
- Below Pb, a Tarner-type step from the previous pressure: Gp = Gp,prev + ½ (Rprev + R)(Np - Np,prev), with Np (Bo - Rs Bg) + Gp Bg = N (Eo + Efw).
- Producing GOR: R = Rs + (krg/kro)(mu_o/mu_g)(Bo/Bg), with the average gas saturation Sg = 1 - Swi - (1 - Swi)(1 - Np/N) Bo/Boi and Corey relative permeabilities: kro = KROMAX So,eff^n_og, krg = KRGMAX Sg,eff^n_g, where Sg,eff = (Sg - Sgc)/(1 - Swi - Sorg - Sgc) and So,eff = (1 - Swi - Sg - Sorg)/(1 - Swi - Sorg - Sgc).
- R is found by relaxed iteration at each pressure.
- Conservation check at every pressure: (N - Np) Bo + [N Rsi - Gp - (N - Np) Rs] Bg = N Boi - N Efw, to within 1 part in 10⁶ of the pore volume, and the free gas in brackets must be non-negative. The largest error is printed in FORC.txt.

The book's case sets c_w = c_f = 0. The GOR comes from an average saturation and is approximate. Time is not part of a tank forecast; it needs a rate model.

## 4. Dry gas p/z (gaspz.py)

Closed volumetric dry gas: p/z = (p_i/z_i)(1 - Gp/G). Ordinary least squares of p/z on Gp (MMscf), G = -intercept/slope. The fitted intercept should be close to the measured p_i/z_i. A history that curves upward points to water influx. z comes from the history table or from DAK.

## 5. Pot aquifer (pot.py)

We = (c_w + c_f) W (p_i - p), with aquifer pore volume W = (theta/360) pi (r_e² - r_R²) h phi/5.615 RB. The aquifer responds instantly, so the model suits small aquifers only.

## 6. Fluid properties (blackoil.py)

| Property | Correlation | Notes |
|---|---|---|
| Rs (p ≤ Pb), Pb from Rsi | Standing | If Rsi is given, Rs is scaled so that Rs(Pb) = Rsi |
| Bo (p ≤ Pb) | Standing | |
| Bo (p > Pb) | Bob exp(-co (p - Pb)) for a constant co; otherwise Vasquez-Beggs co = A/p, giving Bob (Pb/p)^A | A = (-1433 + 5 Rsi + 17.2 T - 1180 gamma_g + 12.61 API)/10⁵ |
| z | Dranchuk-Abou-Kassem, Sutton pseudocriticals | z = 0.904807 at 3000 psia, 200 F, gamma_g 0.65 (test) |
| Bg | 0.00504 z T/p, RB/scf | 0.0282793 z T/p would be ft³/scf and must not be mixed with Bo in RB/STB |
| mu_o | Beggs-Robinson (dead and saturated), Vasquez-Beggs above Pb | |
| mu_g | Lee-Gonzalez-Eakin | |

## 7. Synthetic histories (matbal_synthetic.py)

- The oil rate follows an Arps decline.
- Pressure is solved each day from section 1, with the producing GOR from section 3, so the noise-free history fits section 1 exactly.
- Surveys are spaced survey_days ± survey_jitter apart.
- Gaussian noise is added to pressure (psi) and to the period-average rates (fractions).
- The same seed always gives the same data.
