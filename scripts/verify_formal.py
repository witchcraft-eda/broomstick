#!/usr/bin/env python3
"""Reproducible formal verification and fuzzing runner for Broomstick (Tier-1 WSL2/Linux).

Executes:
  1. `cargo kani` across all committed `#[cfg(kani)]` harnesses in
     `broomstick-core`, `broomstick-interval`, `broomstick-views`, and `broomstick-roots`.
  2. `cargo +nightly fuzz run` across all four fuzz targets under `fuzz/fuzz_targets/`:
     `interval_decimal`, `aaa_rational`, `pot_mle`, and `continuation`.

Usage:
  python3 scripts/verify_formal.py                 # run both Kani and bounded fuzzing
  python3 scripts/verify_formal.py --kani-only     # run Kani harnesses only
  python3 scripts/verify_formal.py --fuzz-only --fuzz-seconds 60
  python3 scripts/verify_formal.py --check-only    # audit harness/target files without running
"""

from __future__ import annotations

import argparse
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent

KANI_CRATES: list[tuple[str, list[str]]] = [
    ("broomstick-core", ["--all-features"]),
    ("broomstick-interval", ["--all-features"]),
    ("broomstick-views", ["--all-features"]),
    ("broomstick-roots", ["--all-features"]),
]

FUZZ_TARGETS: list[str] = [
    "interval_decimal",
    "aaa_rational",
    "pot_mle",
    "continuation",
    "gek",
    "ticks",
    "marching_squares",
    "chebfun",
    "hmc",
    "complex_special",
]


def run(cmd: list[str], cwd: pathlib.Path) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)


def check_sources() -> None:
    for crate, _ in KANI_CRATES:
        proof_file = ROOT / "crates" / crate / "src" / "kani_proofs.rs"
        if not proof_file.is_file():
            raise FileNotFoundError(f"missing Kani proof file: {proof_file}")
        text = proof_file.read_text(encoding="utf-8")
        count = text.count("#[kani::proof]")
        if count == 0:
            raise RuntimeError(f"no #[kani::proof] harnesses found in {proof_file}")
        print(f"[check] {crate}: {count} Kani proof harness(es) in {proof_file.relative_to(ROOT)}")

    fuzz_manifest = ROOT / "fuzz" / "Cargo.toml"
    if not fuzz_manifest.is_file():
        raise FileNotFoundError(f"missing fuzz manifest: {fuzz_manifest}")

    for target in FUZZ_TARGETS:
        target_file = ROOT / "fuzz" / "fuzz_targets" / f"{target}.rs"
        if not target_file.is_file():
            raise FileNotFoundError(f"missing fuzz target: {target_file}")
        print(f"[check] fuzz target ready: {target_file.relative_to(ROOT)}")


def run_kani() -> None:
    if shutil.which("cargo-kani") is None:
        raise RuntimeError(
            "cargo-kani is not installed on this host. "
            "Install via `cargo install --locked kani-verifier && cargo kani setup` "
            "(recommended on Linux/WSL2 Zen 5)."
        )

    for crate, extra in KANI_CRATES:
        run(["cargo", "kani", "-p", crate, *extra], cwd=ROOT)


def run_fuzz(seconds: int) -> None:
    if shutil.which("cargo-fuzz") is None:
        raise RuntimeError(
            "cargo-fuzz is not installed on this host. "
            "Install via `cargo install cargo-fuzz` (requires Linux/WSL2 or macOS nightly)."
        )

    fuzz_dir = ROOT / "fuzz"
    for target in FUZZ_TARGETS:
        run(
            [
                "cargo",
                "+nightly",
                "fuzz",
                "run",
                target,
                "--",
                f"-max_total_time={seconds}",
            ],
            cwd=fuzz_dir,
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Broomstick Kani + cargo-fuzz verification.")
    parser.add_argument("--kani-only", action="store_true", help="Run Kani harnesses only.")
    parser.add_argument("--fuzz-only", action="store_true", help="Run cargo-fuzz targets only.")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify Kani harness and fuzz target files exist without invoking tools.",
    )
    parser.add_argument(
        "--fuzz-seconds",
        type=int,
        default=30,
        help="Per-target fuzzing time budget in seconds (default: 30).",
    )
    args = parser.parse_args()

    check_sources()
    if args.check_only:
        return 0

    if not args.fuzz_only:
        run_kani()

    if not args.kani_only:
        run_fuzz(args.fuzz_seconds)

    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        sys.exit(1)
