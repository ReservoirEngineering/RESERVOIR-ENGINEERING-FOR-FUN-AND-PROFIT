# Reservoir lab reference kit

The finished unconventional reservoirs lab, split into a shared framework and module content, with the tools used to check it. Build new modules from this kit, not from scratch, so the style and quiz behavior stay the same.

## Layout

```
build.py            assembles src/ into dist/<name>.html (one self-contained page)
STYLE.md            conventions and quiz rules
src/
  head.html         title, viewport, font link   -> EDIT per module
  style.css         all CSS (module colors --mc, --ml)   -> EDIT colors only
  body.html         the page: hero, modules, review, capstone   -> CONTENT
  tail.html
  js/               joined in file-name order
    05-config.js        storage key   -> EDIT per module
    10-domain-math.js   reservoir numerics, models, generators   -> CONTENT
    20-ui-core.js       DOM helper, saved state, formatting, charts (pins, cursor readout)   -> FRAMEWORK
    25-what-to-notice.js  "What to notice" and calculation text per lab   -> CONTENT
    30-controls.js      lab shell, typed sliders, presets, check constructors   -> FRAMEWORK
    40-quiz-content.js  every quiz item and worked example   -> CONTENT
    50-checks-engine.js shuffle, rendering, per-option explanations, reviews, progress   -> FRAMEWORK (MODSUM key points are CONTENT)
    60-labs.js          lab1 ... lab9   -> CONTENT
    70-page-wiring.js   nav, drawer, glossary, hook, rating, export   -> MIXED (GLOSS, OUTCOMES, hook are CONTENT)
    75-stepper.js       step-by-step mode   -> FRAMEWORK
    80-boot.js          start-up   -> FRAMEWORK
tools/              checks (Node plus Playwright; see below)
dist/unconventional.html   the built page
```

Part 1 (Fundamentals) was converted to this format on 11 Dec 2026 and its source is in `../source/part1/`. Its engine renders math and markup in quiz text (the kit's engine escapes text), so use the Part 1 versions of `infra.js` and `ui_engine.js` when a module's questions contain equations. Worked examples there carry `formula`, hint `steps` and a full `sol`.

## Build a module

```
python3 build.py unconventional
```

## Start a new module

1. Copy the whole folder.
2. Change `MODULE.storageKey` in `05-config.js` and the title in `head.html`.
3. Replace the CONTENT files with the new module's material.
4. In `body.html`, keep the pattern: `<section class="mod" id="mN" data-nav="..." data-min="...">` with `.prose` text, `data-lab`, `data-check` and `data-review` hooks. Add a cumulative review section and a capstone.
5. In `40-quiz-content.js`, use `MCQ`, `MS` (select all) and `NUM`, and write a "why" for every option.
6. Run the checks below. Do not publish until they pass.

## Checks (run from the kit folder; need Node and Playwright)

| Command | What it checks |
| --- | --- |
| `node tools/qa_load.js` | Loads with no console errors (a failed Google Fonts request is harmless offline) and reports the step count and lab counts |
| `node tools/qa_walk_steps.js` | Walks every step: horizontal overflow and NaN or undefined text |
| `node tools/qa_labs.js` | Exercises the labs: presets, pins, typed values |
| `node tools/qa_all_checks.js` | Completes every quiz item programmatically; expect all checkpoints done and no errors |
| `node tools/qa_screens.js` | Screenshots at desktop, phone (390 px) and dark theme |
| `node tools/quiz_audit.js` | Correct-answer position and length bias; expect the longest-correct share near or below one third |
| `node tools/test_gas_math.js` | z-factor and viscosity sanity values |

`qa_labs.js` and `qa_screens.js` contain checks tied to the unconventional lab's ids (lab5, lab8, lab9). Adapt them for another module. `quiz_audit.js` carries a copy of the quiz bank, so refresh it from `40-quiz-content.js` before running it on a changed bank.

## Known limits

- The framework and content split is by file, not a formal library. A few content items sit inside framework files (MODSUM, GLOSS, OUTCOMES, hook text). Edit those for each module.
- Bug fixes to framework files must be copied into every module until a shared library replaces the copies.
- No real field data is included. Label synthetic data as synthetic.
