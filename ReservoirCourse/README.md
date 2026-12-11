# Integrated Reservoir Engineering: companion site

Files:
index.html, units-constants.html, pricing-notes.html, part1-fundamentals.html, part2-fluid-flow.html,
part3-material-balance.html, part4-transient-well-testing.html,
part5-recovery-optimization.html (Part 5 landing page), part5-1-unconventional.html (module 5.1),
part6-economics-ethics.html

kit/ holds the reference implementation used to build new modules: shared framework, the unconventional-lab content, a build script and QA tools. See kit/README.md.

Adding a module to Part 5: save the built page as part5-N-name.html in this folder, then add one list item to the Part 5 card in index.html and one to the list in part5-recovery-optimization.html.

index.html is edited directly. build_site.js is the older generator used for the first version of the hub; do not re-run it, because it would overwrite the reference pages.
