# Part 2 source (Reservoir Fluid Flow Lab)

Source of truth for `../part2-fluid-flow.html`.

Build: `node build.js` writes `index.html` here. Copy it over `../part2-fluid-flow.html`. `build.js` needs KaTeX (`/opt/npm-tools/node_modules/katex` in Claude's workspace; change the path elsewhere) and converts the math markers (`⟪ ⟫` display, `⟦ ⟧` inline) to MathML. `{{IMG:name}}` placeholders are filled from `imgs.json`.

Files: `body.html` (12 modules plus cumulative review), `M*.js` and `checks_*.js` (numeric items, derivations, worked examples), `quiz_new.js` (multiple choice), `quiz_add.js` (lab-linked numeric items, select-all items, cumulative review), `worked_rules.js` (formula, hints, solution), `wn.js` ("What to notice", key points), `labs_*.js` (18 labs), `engine2.js`, `infra.js` (plots with collision-safe labels, controls), `ui_engine.js`, `stepper.js` (NEXT and Back pages), `wire.js` (start-up).

Relative permeability data use the appendix SCAL set (Example 8). Storage key: `ucrl-p2-v2`.

Checks (run from this folder against the built `index.html`): `node tools/quiz_audit.js`, `node tools/qa_p1.js index.html`, `node tools/qa2.js`, `node tools/qa_steps.js index.html`.

"Run it yourself" boxes (class `runit`) describe the matching Python codes in the repository's `pvt-and-fluid-properties/` folder, with their input files and results (Part 1: modules 9 and 11; Part 2: module 10). Keep their numbers in step with those codes.
