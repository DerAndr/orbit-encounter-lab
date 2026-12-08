"""Reproduce the W2-D4 Bernstein enclosure and randomized audit calculations."""

import argparse
import json
from pathlib import Path

from .bernstein import (
    run_offline_curved_keyhole_verification,
    unit_test_bernstein_enclosure,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--enclosure-only", action="store_true")
    mode.add_argument("--offline-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2), default=2)
    parser.add_argument("--pi-cert", type=float, default=0.05)
    parser.add_argument("--tau-g", type=float, default=0.05)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.pi_cert <= 1:
        parser.error("--pi-cert must be in (0, 1]")
    if not 0 < args.tau_g < float("inf"):
        parser.error("--tau-g must be positive and finite")

    live = not (args.enclosure_only or args.offline_only)
    if live:
        from orbit_encounter_lab.assets import require_assets
        from .audit_live import run_live

        require_assets()

    result = {"unit_test_bernstein_enclosure": unit_test_bernstein_enclosure()}
    if not args.enclosure_only:
        fixture = json.loads(Path(__file__).with_name("audit-inputs.json").read_bytes())
        result["offline_1024_repeat_verification"] = (
            run_offline_curved_keyhole_verification(
                fixture["solar_proposal"],
                pi_cert=args.pi_cert,
                tau_g=args.tau_g,
            )
        )
        if live:
            result.update(run_live(args, fixture))
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
