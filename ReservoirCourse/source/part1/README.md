# Part 1 source (Reservoir Fundamentals Lab)

Source of truth for `../part1-fundamentals.html`.

Build: `node build.js` writes `index.html` here. Copy it over `../part1-fundamentals.html`. `build.js` needs KaTeX (`/opt/npm-tools/node_modules/katex` in Claude's workspace; change the path elsewhere) and converts the math markers in the sources to MathML and fills the `{{IMG:name}}` placeholders from `imgs.json`.

Files: `body_*.html` (modules), `checks_*.js` (numeric items, derivations, worked examples, glossary), `quiz_new.js` (multiple choice, select-all, cumulative review), `worked_rules.js` (formula, hints, solution for the worked examples), `wn.js` ("What to notice", calculation notes, key points), `labs_*.js`, `engine*.js`, `phdata.js`, `infra.js` (plots, controls), `ui_engine.js` (checks, reviews, navigation), `stepper.js` (NEXT and Back pages), `wire.js` (start-up).

Storage key: `ucrl-p1-v2`. Change it if progress should reset.

Checks (Node plus Playwright, run from this folder against the built `index.html`): `node tools/quiz_audit.js`, `node tools/qa_p1.js index.html` (checks, labs, themes, overflow), `node tools/qa2.js` (label overlap, images, storage blocked), `node tools/qa_steps.js index.html` (walks every step at desktop and phone width).

"Run it yourself" boxes (class `runit`) describe the matching Python codes in the repository (Part 1: `rock-properties/` in modules 3 and 5, `pvt-and-fluid-properties/` in modules 9 and 11; Part 2: `pvt-and-fluid-properties/` in module 10), with their input files and results. Keep their numbers in step with those codes.
