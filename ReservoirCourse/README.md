# Integrated Reservoir Engineering: companion site

Files:
index.html (the hub, edited directly), units-constants.html, pricing-notes.html,
part1-fundamentals.html, part2-fluid-flow.html, part3-material-balance.html, part4-transient-well-testing.html,
part5-1-forecasting-primary-recovery.html (5A), part5-2-waterflooding-eor-simulation.html (5B),
part6-1-unconventional.html (6.1, the only Part 6 module),
part7-1-project-economics.html (7A), part7-2-risk-and-decisions.html (7B), part7-3-professionalism-and-ethics.html (7C).
part5-recovery-optimization.html, part6-unconventional.html and part7-economics-ethics.html are short landing pages that list each part's module pages; the hub links straight to the module pages.

source/part1/ holds the source and build for part1-fundamentals.html (see its README).

kit/ holds the reference implementation used to build new modules: shared framework, the unconventional-lab content, a build script and QA tools. See kit/README.md.

Adding a module to Part N: save the built page as partN-M-name.html in this folder, then add one list item to the Part N card in index.html and one to the list on the Part N landing page. Part numbers follow the book's LaTeX Parts (see kit/STYLE.md).

index.html is edited directly. build_site.js is the older generator used for the first version of the hub; do not re-run it, because it would overwrite the reference pages.

"Run it yourself" boxes (class `runit`) link modules to the Python codes in the repository. Part 6.1, which is edited directly, has them in module 7 (`production-data-analysis/compare.py`) and module 8 (`production-data-analysis/blasingame.py`).

"From the field" stories: in Parts 4, 5A, 5B, 7A, 7B and 7C, a "From the field" box that still says
"Add your own story here" is left out when the page is built (see build.js in each source folder).
To publish a story, replace that placeholder text in the source body file with the story, run
`node build.js` in that folder and copy index.html over the live page; the box then appears.
