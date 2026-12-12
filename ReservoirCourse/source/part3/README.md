# Part 3 source (Reservoir Material Balance Lab)

Source of truth for `../../part3-material-balance.html`.

Build: `node build.js` writes `index.html` here. Copy it over `../../part3-material-balance.html`. `build.js` needs KaTeX (`/opt/npm-tools/node_modules/katex` in Claude's workspace; change the path elsewhere) and converts the math markers (`⟪ ⟫` display, `⟦ ⟧` inline) to MathML. Inside a math marker in a backtick string, `${expr}` values are substituted after KaTeX runs.

Files: `body_a.html`, `body_b.html`, `body_c.html` (12 modules, cumulative review, wrap-up), `quiz_a.js` and `quiz_b.js` (all checks; answers are computed from the engine), `worked.js` and `worked_rules.js` (worked examples: formula, three hints, solution), `derivs.js` (derivations, glossary, outcomes), `wn.js` ("What to notice", key points), `labs_a.js`, `labs_b.js`, `labs_c.js` (13 labs), `engine3.js` (numerics), `infra.js` (plots with collision-safe labels, controls), `ui_engine.js`, `stepper.js` (NEXT and Back pages), `wire.js` (start-up).

Data: the Reveille reservoir, PVT and forecast inputs come from the repository data files and are embedded in `engine3.js`. The history in labs 6 and 11, the influx fraction in lab 7 and the Reveille forecast fluid properties are synthetic and labelled so in the page. Storage key: `ucrl-p3-v1`.

Checks (run from this folder against the built `index.html`): `node tools/quiz_audit.js`, `node tools/qa_p1.js index.html`, `node tools/qa_steps.js index.html`. `tools/dump_checks.js` loads the check definitions for the audit.
