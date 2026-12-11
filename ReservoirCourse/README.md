# Integrated Reservoir Engineering: companion site

Files:
index.html, units-constants.html, pricing-notes.html, part1-fundamentals.html, part2-fluid-flow.html,
part3-material-balance.html, part4-transient-well-testing.html,
part5-recovery-optimization.html (Part 5 landing page, no modules yet),
part6-unconventional.html (Part 6 landing page), part6-1-unconventional.html (module 6.1),
part7-economics-ethics.html

source/part1/ holds the source and build for part1-fundamentals.html (see its README).

kit/ holds the reference implementation used to build new modules: shared framework, the unconventional-lab content, a build script and QA tools. See kit/README.md.

Adding a module to Part N: save the built page as partN-M-name.html in this folder, then add one list item to the Part N card in index.html and one to the list on the Part N landing page. Part numbers follow the book's LaTeX Parts (see kit/STYLE.md).

index.html is edited directly. build_site.js is the older generator used for the first version of the hub; do not re-run it, because it would overwrite the reference pages.
