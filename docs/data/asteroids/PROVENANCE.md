# Asteroid figure data

The [SHA-256 manifest](SHA256.json) covers the six object-specific CSV exports. The [plot script](plot.py) regenerates the exports and SVG figures from the public archives. It performs no orbital integration or new fit.

    python docs/data/asteroids/plot.py

| Export | Source and selection |
|---|---|
| [433 Eros minima](eros-minima.csv) | [Isolation archive](../everhart27_isolation_eros.json), `runs[0].all_geocentric_minima`, frozen JPL solution 659. Epochs are JD TDB and distances are geocentric kilometers. |
| [99942 Apophis minima](apophis-minima.csv) | [Isolation archive](../everhart27_isolation_apophis.json), `nominal.all_geocentric_minima`, frozen JPL solution 220. The additional projected flyby uses the [reference trajectory samples](../apophis-flyby-2029.json). |
| [2013 GM3 optical scores](gm3-optical-exposures.csv) | The [per-observation optical score archive](../wave3/optical-exposures.csv), filtered by object. The plotted points use Newtonian weighted least squares. The 25-point block is shared by the two cutoffs. The [return-search CSV](../wave3/gm3-return-search.csv) records a separate orbital experiment. |
| [2024 YR4 optical scores](yr4-optical-exposures.csv) | The same per-observation score archive, filtered by object. The plotted points use Newtonian weighted least squares on the same 41 scored observations at both release cutoffs. |
| [2026 OS weighted ensemble](os2026-ensemble.csv) | [Turnover archive](../turnover-studies.json), `os2026.ensemble_profiles`. Probability and standard error are dimensionless. The variants share an ensemble and are paired. |
| [2022 SX55 paired counts](sx55-ensemble.csv) | The same turnover archive, `sx55_2022.counts`. These are unweighted classification counts on paired trajectories. The probability shown on the object page is the separately archived weighted estimate. |

The [CPU provenance](../CPU-PROVENANCE.md) identifies the nominal orbit snapshots and reference ephemerides. The [optical and search provenance](../wave3/PROVENANCE.md) identifies the MPC sources, holdout definitions, and search settings. The [turnover provenance](../TURNOVER-PROVENANCE.md) describes the historical orbit scenarios and the ensemble event definition.
