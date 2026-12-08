# Agent Guidelines for `orbit-encounter-lab`

## 1. Scientific Execution and Automated Verification

Run all numerical checks, archive audits, and website regression tests through the CLI rather than manual browser inspection:

```bash
# Offline JSON digest, keyhole-turnover, and Wave 2 identity verification
python -m unittest discover -s tests -p "test_*.py"
python hardware/verify_archive.py

# Installed package archive & synthetic root-isolation check
orbit-lab verify --archives docs/data

# Headless Chromium trilingual & no-JS fallback verification
python tests/check_site.py
```

- Preserve published evidence JSON archives (`src/orbit_encounter_lab/data/*.json`, `docs/data/*.json`, `hardware/*.json`) byte-for-byte, including LF line endings and recorded SHA-256 digests. Any intentional scientific revision must record the exact reproduction command, force model, coordinate frame, TDB epoch, seed, and updated manifest hashes.
- Change one factor per diagnostic pair: hold initial states, random draws, and importance weights fixed when comparing force models, step schedules, floating-point time representations, or CPU/GPU implementations.

## 2. English-Only Code & Documentation Policy

- All source code (`.py`, `.c`, `.cpp`, `.cu`, `.h`), test suites, build scripts, Markdown documentation (`AGENTS.md`, `README.md`, `RESEARCH-LOG.md`, `hardware/README.md`, `docs/data/*-PROVENANCE.md`), JSON files, and executable JavaScript (`docs/app.js`, `docs/apophis-clock.js`, `docs/measurements.js`) must be written **strictly in English (`0` Cyrillic characters)**.
- Russian text is permitted **only** in the four static website localization files under `docs/`: `index.html`, `content.js`, `apophis-clock-content.js`, and `gpu-content.js`.
- Always wrap localized HTML table headers in trilingual spans (`lang="en"`, `lang="ru"`, `lang="de"`) so non-English labels never leak into untagged `<th>` or `<td>` elements.

## 3. Scientific Terminology and Typography Standards (EN / RU)

- **English (AAS / *The Astronomical Journal* / *CMDA* standard):**
  - Use **100% American astronomical English** consistently (`center`, `geocenter`, `catalog`, `meters`, `kilometers`, `fibers`, `standardized`, `randomized`, `centered`, `recentered`, `minimizing`, `realizations`, `linearized`, `modeled`, `unmodeled`), serial (Oxford) commas, and typographic minus signs (`−`, `U+2212`).
  - Use precise celestial-mechanics and numerical-analysis terms: `full DE441 dynamical force model` and `full gravitational model` (avoid `mission force profile` or `mission gravity`), `JPL reference SPK ephemeris` (avoid `mission SPK`), `floating-point time representation`, `single-double time`, `two-part FP64 time (t = T_ref + δt)`, and `time-rounding drift` (avoid `numerical clocks`, `split-clock`, `two words`, or `clock defect`), `27th-order implicit Gauss–Radau collocation (14 left Gauss–Radau nodes)`, `explicit 12-stage, 8th-order Dormand–Prince scheme (DOP853)`, `virtual asteroids (orbital clones)`, lowercase `b-plane`, `a priori discovery of resonant impact branches` along the `Line of Variations (LOV)`, `one-dimensional fibers` (for 1D lines fixing five transverse coordinates in 6D state space), and `6D Bernstein polynomial range bounds` with a `randomized Horvitz–Thompson difference estimator`.
  - State explicit power-of-ten unit scale factors across all languages whenever numerical values are rescaled (e.g., `km per 10⁻¹⁵ au/d²`), define obliquity $\gamma$ as the angle between spin angular momentum and the orbital angular momentum normal ($\gamma > 90^\circ$ retrograde), and render MathML time derivatives ($\dot{\rho}$, $\dot{\omega}$) with an overdot (`\u02d9`) rather than a macron bar.
- **Russian Website Localization (RAS / *Astronomicheskii Vestnik* standard):**
  - Write idiomatic Russian celestial-mechanics prose free of literal English calques: use authentic terms for narrow resonant impact strips (never literal calques of *keyhole*), principal axis of the dispersion ellipsoid / region of possible motions (never literal *line of variations*), model orbits/trajectories (never *clones*), target/image plane of encounter (*kartinnaya ploskost'*), equator-to-orbit inclination, 27th-order Everhart-type implicit collocation at Gauss–Radau nodes, Dormand–Prince scheme, Runge step-doubling rule, two-part time representation, importance sampling (*metod sushchestvennoi vyborki*), and sub-box range rejection via Bernstein polynomials with Horvitz–Thompson weights $1/\pi$.
  - Use impersonal academic passive voice on the website, decimal commas, non-breaking thin spaces in multi-digit numbers, and full Russian month names.

## 4. Repository Hygiene

- Never commit local scratch files, machine-specific filesystem paths, private working notes, or external workspace files into this repository.
- Before every `git commit`, inspect staged file names and `git diff --cached`; before every `git push`, inspect outgoing commits to verify repository cleanliness and LF line endings.
