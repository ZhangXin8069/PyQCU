#!/usr/bin/env python3
"""Contracts for the stale-CMake-cache fallback used by make.sh and setup.py.

A pinned ``PYQCU_KUPL_BUILD_DIR`` may carry a ``CMakeCache.txt`` generated for a
different source tree (an sdist built in a pip temporary directory, then the
developer's checkout).  Before 0.1.20 CMake refused to configure, ``setup.py``
only logged a warning, and the wheel silently shipped without ``libqcu.so``.
Both entry points now fall back to ``<build>-<tag>``; these tests pin the two
halves of that contract and make sure they agree on the tag.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def _setup_namespace() -> dict:
    """Execute setup.py up to its ``setup(...)`` call.

    Importing the module would run setuptools; slicing on the top-level call
    keeps the helpers reachable without invoking a build.
    """
    source = (ROOT / "setup.py").read_text()
    body = source.rsplit("\nsetup(\n", 1)[0]
    namespace: dict = {"__file__": str(ROOT / "setup.py"), "__name__": "setup_probe"}
    exec(compile(body, "setup.py", "exec"), namespace)  # noqa: S102 - repo-owned
    return namespace


def _setup_source_tag() -> str:
    """Read ``_source_tag`` out of setup.py without importing it (it calls setup())."""
    return _setup_namespace()["_source_tag"]


class StaleCacheFallbackTests(unittest.TestCase):
    def test_make_sh_and_setup_agree_on_the_tag(self) -> None:
        source_tag = _setup_source_tag()
        target = ROOT / "cpp" / "kupl" / "qcu"
        expected = hashlib.sha1(str(target.resolve()).encode()).hexdigest()[:8]
        self.assertEqual(source_tag(target.resolve()), expected)

        script = (ROOT / "cpp" / "kupl" / "qcu" / "make.sh").read_text()
        self.assertIn("sha1sum | cut -c1-8", script)
        self.assertIn("CMAKE_HOME_DIRECTORY", script)

    def test_make_sh_redirects_a_foreign_cache(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            build_dir.mkdir()
            (build_dir / "CMakeCache.txt").write_text(
                "CMAKE_HOME_DIRECTORY:INTERNAL=/nonexistent/other/checkout\n")
            output = subprocess.run(
                ["bash", "cpp/kupl/qcu/make.sh", "--check"],
                cwd=ROOT, capture_output=True, text=True,
                env={"PATH": "/usr/bin:/bin", "PYQCU_KUPL_BUILD_DIR": str(build_dir)},
            )
            # --check exits before the redirect; the printed directory is the
            # caller's, which is what makes the redirect a build-time decision.
            self.assertEqual(output.returncode, 0)
            self.assertIn(str(build_dir), output.stdout)

    def test_setup_redirects_a_foreign_cache(self) -> None:
        namespace = _setup_namespace()
        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            build_dir.mkdir()
            (build_dir / "CMakeCache.txt").write_text(
                "CMAKE_HOME_DIRECTORY:INTERNAL=/nonexistent/other/checkout\n")
            fallback = namespace["_stale_cache_fallback"](
                build_dir, ROOT / "cpp" / "kupl" / "qcu")
            self.assertIsNotNone(fallback)
            assert fallback is not None
            self.assertEqual(fallback.parent, build_dir.parent)
            self.assertTrue(fallback.name.startswith("build-"))
            self.assertRegex(fallback.name, r"^build-[0-9a-f]{8}$")

    def test_setup_keeps_a_matching_cache(self) -> None:
        namespace = _setup_namespace()
        target = (ROOT / "cpp" / "kupl" / "qcu").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            build_dir = Path(tmp) / "build"
            build_dir.mkdir()
            (build_dir / "CMakeCache.txt").write_text(
                f"CMAKE_HOME_DIRECTORY:INTERNAL={target}\n")
            self.assertIsNone(
                namespace["_stale_cache_fallback"](build_dir, target))


if __name__ == "__main__":
    unittest.main()
