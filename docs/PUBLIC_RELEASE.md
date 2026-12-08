# Public release scope

Maintain this export separately from the private working repository using an explicit file allowlist.

Included: core astrometry, observer geometry, widths, photometry, XML export, visualization, synthetic tests, documentation, provisional paper citation and the approved association catalogue.

Excluded: manuscript sources and figures, original FITS/FZ/XML/TSV observations, trajectory/orbit solutions, generated outputs, reports, collaborator comments, experiments, paper-generation scripts and credentials. Example event identifiers and observational methods in code are intentionally public.

Before publication:

1. Confirm author approval of the release scope and catalogue.
2. Select a software licence with the rightsholders.
3. Run tests and inspect the explicit export manifest.
4. Publish only the clean public-release branch, whose root snapshot contains the approved file set. The old local export branch includes research helpers removed from this release; keep that branch local and do not push all branches. Do not copy the private repository history or make the private working repository public.
5. Update the provisional citation when publication metadata becomes available.

Generated local outputs stay ignored. Original observation data are not licensed or redistributed by this code export.
