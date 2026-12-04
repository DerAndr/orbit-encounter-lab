"""Regenerate the stored 2009 importance proposal draw with NumPy."""
import json
from pathlib import Path

import numpy as np


SEED = 39061721
N = 1536

# First fitted branch from each of three archived pilot snapshots.
SOLAR_PILOT = [
    -2.7654924854366483, 0.01184822732843879, -0.03477592247037641,
    -0.025325227540427243, 0.005700890619192479, 0.13678587093412922,
    -2.5448863146836567e-08, -2.1737920295233256e-07, -2.2535962903774753e-07,
    -1.368632705216255e-06, -3.0682560157414064e-06, -1.032121192908358e-05,
    2.2207119062889613e-07, 4.515090917009841e-07, 3.1482276494215624e-06,
    -2.3895630177473794e-07, -4.4685902187546394e-07, -2.0081993412667413e-08,
    -2.116886109719703e-07, -8.361406123155637e-08, 2.2642712477777965e-06,
]
FULL_FORCE_PILOT = [
    -2.7641745899186905, 0.011848099320778599, -0.03477623135419177,
    -0.025327204258568405, 0.00570120467053555, 0.13678580057787898,
    -2.517941579953162e-08, -2.0887087515158199e-07, -2.2333777210476784e-07,
    -1.360314525222337e-06, -3.0690036488173612e-06, -1.0324119629527589e-05,
    2.1943192661047732e-07, 4.498291194816749e-07, 3.1371141794827095e-06,
    -2.4887834675223675e-07, -4.443195191578679e-07, -1.782384100696121e-08,
    -2.0304665242749736e-07, -9.088220597429624e-08, 2.269722570773236e-06,
]
NONGRAVITATIONAL_PILOT = [
    -2.2142707165961357, 0.01184858430856524, -0.03477615172478238,
    -0.025326239904621392, 0.0057011392997905535, 0.13678136582261877,
    -1.9148048034278655e-08, -2.1069862798837034e-07, -2.2596826275153316e-07,
    -1.3702646757582193e-06, -3.0415895948739893e-06, -1.0316952499291736e-05,
    2.2418910932631097e-07, 4.359604537932239e-07, 3.152047864000307e-06,
    -2.4764757577493796e-07, -4.480841770066369e-07, -3.598630478764998e-08,
    -2.1065251189174078e-07, -9.357651050703134e-08, 2.2740925797858774e-06,
]
MIDDLE_PILOT = np.mean([SOLAR_PILOT, FULL_FORCE_PILOT], axis=0)
BRANCHES = [
    (SOLAR_PILOT, 0.0005626296046290072),
    (FULL_FORCE_PILOT, 0.000562672537910818),
    (NONGRAVITATIONAL_PILOT, 0.0005654315800340863),
    (MIDDLE_PILOT, 0.00009),
]


def draw_proposal():
    rng = np.random.default_rng(SEED)
    z = rng.normal(size=(N, 6))
    labels = rng.random(N)
    shifted = rng.normal(size=N)
    y = z[:, 1:]
    features = np.column_stack(
        [np.ones(N), *y.T, *(y[:, i] * y[:, j] for i in range(5) for j in range(i + 1))]
    )
    centers = [features @ coeff for coeff, _ in BRANCHES]
    base_share = 0.1
    shifted_share = 0.9
    for j, (center, (_, sigma)) in enumerate(zip(centers, BRANCHES)):
        lower = base_share + shifted_share * j / len(BRANCHES)
        upper = base_share + shifted_share * (j + 1) / len(BRANCHES)
        active = (labels >= lower) & (labels < upper)
        z[active, 0] = center[active] + sigma * shifted[active]
    relative_density = np.full(N, base_share)
    for center, (_, sigma) in zip(centers, BRANCHES):
        residual = (z[:, 0] - center) / sigma
        relative_density += shifted_share / len(BRANCHES) / sigma * np.exp(
            0.5 * (z[:, 0] ** 2 - residual ** 2)
        )
    return z, 1 / relative_density


def main():
    archive = json.loads(Path(__file__).with_name("apophis2009-clones.json").read_bytes())
    z, weights = draw_proposal()
    np.testing.assert_allclose(z, archive["z"], atol=5e-14, rtol=0)
    # Tiny BLAS differences in conditional centers can be amplified by narrow widths.
    np.testing.assert_allclose(weights, archive["weights"], atol=2e-11, rtol=2e-10)
    print(f"{N} clones reproduced (seed {SEED}, NumPy {np.__version__})")
    print(f"Maximum absolute coordinate difference: {np.max(np.abs(z - archive['z'])):.3g}")
    print(f"Maximum absolute weight difference: {np.max(np.abs(weights - archive['weights'])):.3g}")


if __name__ == "__main__":
    main()
