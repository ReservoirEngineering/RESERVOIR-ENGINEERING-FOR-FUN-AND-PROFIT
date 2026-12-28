# Part 5A: Forecasting Primary Recovery (source)

Single-file module built with `node build.js` (needs KaTeX at /opt/npm-tools/node_modules/katex). Output: `index.html`, copied to `../../part5-1-forecasting-primary-recovery.html`.

- `engine5a.js` decline, terminal-decline, multilayer, fitting, gas deliverability and gas-decline calculations (verified in Node).
- `body_a.html`, `body_b.html` module text (math in ⟦ ⟧ and ⟪ ⟫ markers, rendered to MathML at build).
- `labs_a.js`, `labs_b.js`, `labs_c.js` the eight labs. `wn.js` what-to-notice notes and key points. `derivs.js` derivations, glossary, outcomes.
- `quiz_a.js`, `quiz_b.js` checks. `worked.js`, `worked_rules.js` worked examples (formula, three hints, full solution).
- `tools/` QA scripts (console and NaN sweep, overlap, steps, quiz audit, screenshots). Run from this folder with `NODE_PATH=$(npm root -g)`.

Synthetic or illustrative inputs are labelled in the labs: Lab 2, Lab 4 layers, Lab 7 test data, Lab 8 inputs. Parsifal 21-1 monthly volumes and the example well history are the supplied data.

"Run it yourself" boxes (class `runit`) describe the matching Python codes in the repository (module 2: `production-data-analysis/dcahw.py`; module 4: `production-data-analysis/compare.py`).
