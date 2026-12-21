#!/usr/bin/env python3
"""Check that KUPL matches and exports the CUDA QCU C ABI surface."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path


_DECLARATION = re.compile(
    r"\b(?P<return_type>void|int)\s+"
    r"(?P<name>(?:apply|test|get|verify)[A-Za-z0-9]+Qcu)\s*"
    r"\((?P<arguments>.*?)\)\s*;",
    re.DOTALL,
)
_EXPORTED_SYMBOL = re.compile(
    r"(?:apply|test|get|verify)[A-Za-z0-9]+Qcu"
)
#: Floor, not equality: the gate catches a lost entry point.  Stout smearing
#: took the surface from 40 to 41 symbols; the Clover-Dirac ABI wrapper
#: (shared with CUDA, backed by the existing KUPL full-operator path) took
#: KUPL from 41 to 42 symbols.
EXPECTED_ABI_SYMBOLS = 42
#: CUDA-only entry points documented by pyqcu.test.kupl_qcu.cuda_only_names.
#: KUPL does not implement these (CUDA block-Krylov persistent preconditioner,
#: physical A-version prolong/restrict/coarse solve, and the tagged level>=2
#: transition stencil builder); the gate is "KUPL contains the CUDA surface
#: minus this allow-list", not exact equality.
KNOWN_CUDA_ONLY = {
    "applyMultigridPhysicalProlongQcu",
    "applyMultigridPhysicalRestrictQcu",
    "applyMultigridACoarseSolveQcu",
    "applyCloverMultigridPreconditionerInitQcu",
    "applyCloverMultigridPreconditionerQcu",
    "applyCloverMultigridPreconditionerEndQcu",
    "applyCloverMultigridGroupSolveQcu",
    "applyCloverMultigridMultiRhsQcu",
    "applyCloverBistabCgMultiRhsQcu",
    "applyMultigridBuildTransitionStencilQcu",
}


def _declarations(path: Path) -> dict[str, tuple[str, tuple[str, ...]]]:
    declarations: dict[str, tuple[str, tuple[str, ...]]] = {}
    for match in _DECLARATION.finditer(path.read_text(encoding="utf-8")):
        arguments = []
        for argument in match.group("arguments").split(","):
            normalized = " ".join(argument.split())
            normalized = re.sub(r"\s+[A-Za-z_]\w*$", "", normalized)
            normalized = re.sub(r"\*[A-Za-z_]\w*$", "*", normalized)
            normalized = re.sub(r"\s*\*\s*", "*", normalized)
            arguments.append(normalized)
        declarations[match.group("name")] = (
            match.group("return_type"),
            tuple(arguments),
        )
    return declarations


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--cuda-header", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = _arguments()
    declared = _declarations(args.header)
    cuda_declared = _declarations(args.cuda_header)
    expected = set(declared)
    output = subprocess.run(
        ["nm", "-D", "--defined-only", str(args.library)],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    exported = set()
    for line in output.splitlines():
        fields = line.split()
        if not fields:
            continue
        symbol = fields[-1].split("@", 1)[0]
        if _EXPORTED_SYMBOL.fullmatch(symbol):
            exported.add(symbol)

    # The surface is a **floor** plus "KUPL contains CUDA": backend-specific
    # additions are legitimate (KUPL-only stout smearing; CUDA's optional
    # trailing left null-vector pointer on the Legacy stencil builder).
    shared = expected & set(cuda_declared)
    signature_differences = sorted(
        name for name in shared if declared[name] != cuda_declared[name])
    allowed_signature_extensions = []
    for name in signature_differences:
        kupl_signature = declared[name]
        cuda_signature = cuda_declared[name]
        if (name == "applyMultigridBuildStencilLocalQcu"
                and cuda_signature[0] == kupl_signature[0]
                and cuda_signature[1][:-1] == kupl_signature[1]
                and cuda_signature[1][-1:] == ("long long",)):
            allowed_signature_extensions.append(name)
    signature_mismatches = sorted(
        set(signature_differences) - set(allowed_signature_extensions))
    kupl_only = sorted(expected - set(cuda_declared))
    cuda_only = sorted(set(cuda_declared) - expected)
    unknown_cuda_only = sorted(set(cuda_only) - KNOWN_CUDA_ONLY)
    missing = sorted(expected - exported)
    unexpected = sorted(exported - expected)
    if len(expected) < EXPECTED_ABI_SYMBOLS:
        print(f"expected header declares only {len(expected)} QCU symbols "
              f"(floor {EXPECTED_ABI_SYMBOLS})")
    if missing:
        print("missing exports:", ", ".join(missing))
    if unexpected:
        print("unexpected exports:", ", ".join(unexpected))
    if unknown_cuda_only or set(kupl_only) - {"applyStoutSmearQcu"}:
        print(
            "declaration set mismatch:",
            f"kupl_only={kupl_only}",
            f"unknown_cuda_only={unknown_cuda_only}",
            f"known_cuda_only={sorted(set(cuda_only) & KNOWN_CUDA_ONLY)}",
        )
    for name in signature_mismatches:
        print(f"signature mismatch {name}: kupl={declared[name]} cuda={cuda_declared[name]}")
    if (len(expected) < EXPECTED_ABI_SYMBOLS or unknown_cuda_only or
            set(kupl_only) - {"applyStoutSmearQcu"} or
            signature_mismatches or missing or unexpected):
        return 1
    print(
        f"PASS: {len(expected)} CUDA-compatible declarations exported"
        f" (allowed signature extensions: {allowed_signature_extensions}; "
        f"known CUDA-only: {len(set(cuda_only) & KNOWN_CUDA_ONLY)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
