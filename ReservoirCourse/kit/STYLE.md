# Style and units sheet

| Topic | Convention |
| --- | --- |
| Units | Field units: psi, ft, md, bbl, Mscf, degF |
| Gas z-factor | Hall-Yarborough (1.40 at 10,000 psi and 200 degF) |
| Gas pseudopressure | Pressure form uses mu*z at p1: delta m is about 2 p1 (p1 - p2) / (mu z at p1). The p-squared form uses mu*z at the average pressure |
| Slip versus compaction | p* = [-b + sqrt(b^2 + 4b/gamma)] / 2. When p* is at or above initial pressure, slip wins from the start |
| Material-balance time | Default is a mild ramp (2500 to 2300 psi over 400 days) so t_mb stays monotonic |
| Reserves | P90 is the low case (1P), P10 the high case (3P). An 80% range should hold the outcome about 80% of the time |
| Math | KaTeX MathML (math tags) |
| Colors | Each module has its own accent (CSS variables --mc and --ml) |
| Fonts | Space Grotesk for headings, Inter for text |
| Gas liquids | Iso-butane liquid content is 0.59 gal/Mscf everywhere |
| Part numbering | Part N is the book's LaTeX Part N: 1 Fundamentals, 2 Fluid Flow, 3 Material Balance, 4 Transient Flow, 5 Recovery and Optimization, 6 Unconventional Reservoirs, 7 Economics and Ethics, 8 Appendix (units, pricing, problem solutions) |
| Phone width | No horizontal overflow at 390 px |
| Learner-facing wording | No "chapter", "textbook" or "supplementary" (use "Model note"). No contrast between lab answers and book answers. No AI back-and-forth |

## Quiz rules
- Options are shuffled at render. Keep answer lengths balanced: the correct option should be the longest in no more than about one third of items. Current value: 9 of 29.
- Every wrong option has its own explanation.
- Use select-all items where more than one statement is true.
- Each module ends with a review; the page ends with a cumulative review that includes multi-step problems.
- Worked examples show the formula first and give hints only. The full solution appears after a correct answer, two wrong tries, or all hints used.

## Lab controls
- Every slider accepts a typed value with units (for example "100 nD").
- Plots have a cursor readout and "Pin this run".
- Every lab has "What to notice" and "Show the calculation".
- Step-by-step mode (NEXT and Back at the bottom, one idea per page) is on by default in every module, with a toggle in the side panel. Approved by Dr. Meehan on 11 Dec 2026; Part 1 and the unconventional lab have it. Use `75-stepper.js` (or `stepper.js` in source/part1) and the step-mode CSS unchanged.
