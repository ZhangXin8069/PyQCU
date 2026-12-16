"""Release gate for PyQCU.

Checks version consistency, sdist contents (including the shipped
``pyqcu.test`` port, while ``pyqcu.testing`` stays out), bilingual
documentation, Sphinx builds, and (with ``--online``) the PyPI and Read the
Docs endpoints.

Examples::

    python -m pyqcu.testing.release_check --offline
    python -m pyqcu.testing.release_check --online
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # Python 3.9/3.10
    tomllib = None

ROOT = Path(__file__).resolve().parents[2]
PAGES = ("quickstart", "production", "overview", "usage", "conversion",
         "true_mg", "solvers", "performance", "install", "troubleshooting")
BLOCK = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.S | re.I)
#: Any fenced block, language tag included: the bilingual gate must cover the
#: bash reproduce/install commands too, not only Python examples.
FENCE = re.compile(r"```([^\n]*)\n(.*?)```", re.S)
RESULT: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool | None, evidence: str) -> None:
    """Record one gate.

    ``ok=None`` means **not verified**, which is distinct from failing: the
    tool needed to run the check is missing, so nothing can be concluded either
    way.  A release machine has no reason to install Sphinx, and reporting an
    uninstalled builder as FAIL trains people to ignore the gate.
    """
    RESULT.append((name, ok, evidence))
    label = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
    print(f"[{label}] {name}: {evidence}")


def version() -> str:
    if tomllib is not None:
        with open(ROOT / "pyproject.toml", "rb") as stream:
            return tomllib.load(stream)["project"]["version"]
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    match = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    if match is None:
        raise RuntimeError("pyproject.toml has no project version")
    return match.group(1)


def check_version(ver: str) -> None:
    import pyqcu

    problems: list[str] = []
    if pyqcu.__version__ != ver:
        problems.append(f"pyqcu.__version__={pyqcu.__version__}")
    for lang in ("en", "zh"):
        conf = (ROOT / "docs" / lang / "conf.py").read_text(encoding="utf-8")
        match = re.search(r'^release\s*=\s*["\']([^"\']+)', conf, re.M)
        if match is None or match.group(1) != ver:
            problems.append(f"docs/{lang}/conf.py release")
        for page in ("overview.md", "install.md"):
            text = (ROOT / "docs" / lang / page).read_text(encoding="utf-8")
            if ver not in text:
                problems.append(f"docs/{lang}/{page}")
    record("version", not problems,
           f"pyproject={ver} package={pyqcu.__version__}"
           + ("" if not problems else "; drift: " + ", ".join(problems)))


def port_modules() -> list[str]:
    """``pyqcu/test/*.py`` basenames every sdist must ship (``__init__.py`` first).

    ``pyqcu.test`` is the shipped fast-test port (``python -m pyqcu.test``), so
    the positive gate asserts the archive carries it, not just that the
    checkout-only ``pyqcu/testing`` tree is absent.
    """
    directory = ROOT / "pyqcu" / "test"
    shipped = sorted(path.name for path in directory.glob("*.py")
                     ) if directory.is_dir() else []
    if "__init__.py" in shipped:
        return shipped
    return ["__init__.py", *shipped]


def check_sdist(ver: str) -> Path:
    archive = ROOT / "dist" / f"pyqcu-{ver}.tar.gz"
    record("sdist exists", archive.is_file(), str(archive))
    if not archive.is_file():
        return archive
    with tarfile.open(archive) as tar:
        names = tar.getnames()
        sources = tar.extractfile(
            f"pyqcu-{ver}/pyqcu.egg-info/SOURCES.txt")
        sources_text = sources.read().decode() if sources else ""
        init = tar.extractfile(f"pyqcu-{ver}/pyqcu/__init__.py")
        init_text = init.read().decode() if init else ""
        pkg = tar.extractfile(f"pyqcu-{ver}/PKG-INFO")
        pkg_text = pkg.read().decode() if pkg else ""
        # A gate over a stale archive blesses a release that omits reviewed
        # fixes: compare every shipped pyqcu/**/*.py member with the checkout.
        mismatched: list[str] = []
        for member in tar.getmembers():
            if not member.isfile():
                continue
            prefix = f"pyqcu-{ver}/pyqcu/"
            if not member.name.startswith(prefix) or not member.name.endswith(
                    ".py"):
                continue
            relative = member.name[len(f"pyqcu-{ver}/"):]
            local = ROOT / relative
            if not local.is_file():
                mismatched.append(relative)
                continue
            if tar.extractfile(member).read() != local.read_bytes():
                mismatched.append(relative)
    version_line = re.search(r'^__version__\s*=\s*["\']([^"\']+)',
                             init_text, re.M)
    pkg_version = re.search(r"^Version:\s*(\S+)", pkg_text, re.M)
    record("sdist version",
           version_line is not None and version_line.group(1) == ver
           and pkg_version is not None and pkg_version.group(1) == ver,
           f"__init__={version_line.group(1) if version_line else None} "
           f"PKG-INFO={pkg_version.group(1) if pkg_version else None}")
    record("sdist matches checkout", not mismatched,
           f"{len(mismatched)} stale/missing member(s)"
           + (": " + ", ".join(mismatched[:5]) if mismatched else ""))
    record("sdist SOURCES present", sources is not None,
           "pyqcu.egg-info/SOURCES.txt present" if sources else "missing")
    record("sdist no testing", not any("pyqcu/testing/" in n for n in names),
           "pyqcu/testing is absent")
    expected = port_modules()
    prefix = f"pyqcu-{ver}/pyqcu/test/"
    missing = [name for name in expected if f"{prefix}{name}" not in names]
    if missing:
        detail = (f"{len(missing)}/{len(expected)} missing: "
                  + ", ".join(missing[:5])
                  + (" ..." if len(missing) > 5 else ""))
    else:
        detail = f"{len(expected)} modules incl. __init__.py"
    record("sdist ships pyqcu.test", not missing, detail)
    record("sdist no binaries",
           not any(n.endswith((".so", ".so.0", ".o", ".dylib"))
                   for n in names),
           "no .so/.o/.dylib members")
    record("sdist native sources",
           any("/cpp/kupl/qcu/src/" in n for n in names)
           and any("/cpp/cuda/qcu/src/" in n for n in names),
           "KUPL and CUDA sources present")
    record("sdist no home paths", "/home/" not in sources_text,
           "SOURCES.txt has no absolute home path")
    record("sdist Chinese README",
           any(name.endswith("/README.zh-CN.md") for name in names),
           "README.zh-CN.md is present")
    try:
        check = subprocess.run(
            [sys.executable, "-m", "twine", "check", str(archive)],
            cwd=ROOT, text=True, capture_output=True)
    except FileNotFoundError:
        record("twine check", None, "twine is not installed")
    else:
        stderr = check.stderr or ""
        if "No module named twine" in stderr:
            # `python -m twine` exits 1 with this message rather than raising,
            # so the FileNotFoundError branch above never sees it.  An
            # uninstalled checker is "not verified", not "the archive is bad".
            record("twine check", None, "twine not installed")
        else:
            tail = (check.stdout or stderr).strip().splitlines()
            record("twine check", check.returncode == 0,
                   tail[-1] if tail else f"exit={check.returncode}")
    return archive


def check_bilingual() -> None:
    failed = []
    for page in PAGES:
        en = FENCE.findall(
            (ROOT / "docs" / "en" / f"{page}.md").read_text(encoding="utf-8"))
        zh = FENCE.findall(
            (ROOT / "docs" / "zh" / f"{page}.md").read_text(encoding="utf-8"))
        # Compare language tag and body of every fenced block (python and bash).
        normalized = [((lang or "").strip().lower(), body) for lang, body in en]
        other = [((lang or "").strip().lower(), body) for lang, body in zh]
        if normalized != other:
            failed.append(page)
    record("bilingual blocks", not failed,
           "all fenced blocks match" if not failed
           else f"mismatch: {failed}")


def check_examples() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "pyqcu.testing.docs_examples", "--keep-going"],
        cwd=ROOT, text=True, capture_output=True)
    tail = (result.stdout or result.stderr).strip().splitlines()[-1]
    record("docs examples", result.returncode == 0, tail)


def check_sphinx() -> None:
    for lang in ("en", "zh"):
        output = ROOT / "data" / "release_check" / f"sphinx-{lang}"
        doctrees = ROOT / "data" / "release_check" / f"doctrees-{lang}"
        result = subprocess.run(
            [sys.executable, "-m", "sphinx", "-b", "html", "-d", str(doctrees),
             "-W", str(ROOT / "docs" / lang), str(output)],
            cwd=ROOT, text=True, capture_output=True)
        if "No module named sphinx" in (result.stderr or ""):
            record(f"sphinx {lang}", None, "sphinx not installed")
            continue
        ok = result.returncode == 0 and (output / "index.html").is_file()
        tail = ""
        if not ok:
            lines = (result.stderr or result.stdout or "").strip().splitlines()
            tail = f" | {lines[-1]}" if lines else ""
        record(f"sphinx {lang}", ok, f"exit={result.returncode}{tail}")


def _fetch(url: str) -> tuple[int, bytes]:
    # Read the Docs rejects the default Python-urllib user agent with HTTP 403.
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) "
                               "pyqcu-release-check/0.1"},
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, b""
    except Exception as error:  # pragma: no cover - network dependent
        return -1, str(error).encode()


def check_pypi(ver: str) -> None:
    status, body = _fetch(f"https://pypi.org/pypi/pyqcu/{ver}/json")
    record("PyPI JSON", status == 200, f"HTTP {status}")
    if status == 200:
        try:
            info = json.loads(body)["info"]
        except Exception as error:
            record("PyPI JSON parse", False,
                   f"{type(error).__name__}: {error}")
        else:
            expected = {
                "Documentation", "Homepage", "Issues",
                "国内开发 (GitLab)", "国内发布 (Gitee)", "国外发布 (GitHub)",
            }
            urls = set((info.get("project_urls") or {}).keys())
            record("PyPI project links", expected <= urls,
                   f"missing={sorted(expected - urls)}")
            record("PyPI repositories section",
                   "## Repositories" in (info.get("description") or ""),
                   "README.md contains ## Repositories")
    latest_url = "https://pypi.org/pypi/pyqcu/json"
    latest_status, latest_body = _fetch(latest_url)
    latest_version = None
    attempt = 1
    for attempt in range(1, 13):
        if latest_status == 200:
            try:
                latest_version = json.loads(latest_body)["info"]["version"]
            except Exception:
                latest_version = None
        if latest_version == ver:
            break
        if attempt < 12:
            time.sleep(5)
            latest_status, latest_body = _fetch(latest_url)
    record("PyPI latest metadata", latest_version == ver,
           f"version={latest_version}, attempt={attempt}")

    simple_url = "https://pypi.org/simple/pyqcu/"
    status, body = _fetch(simple_url)
    attempt = 1
    for attempt in range(1, 13):
        if status == 200 and f"pyqcu-{ver}.tar.gz" in body.decode(
                errors="ignore"):
            break
        if attempt < 12:
            time.sleep(5)
            status, body = _fetch(simple_url)
    record("PyPI simple index", status == 200
           and f"pyqcu-{ver}.tar.gz" in body.decode(errors="ignore"),
           f"HTTP {status}, attempt={attempt}")


def check_rtd(ver: str) -> None:
    for lang in ("en/latest", "zh-cn/latest"):
        status, body = _fetch(f"https://pyqcu.readthedocs.io/{lang}/")
        text = body.decode(errors="ignore")
        record(f"RTD {lang}", status == 200 and ver in text,
               f"HTTP {status}, version_present={ver in text}")


def check_version_free(ver: str) -> int:
    """Fail closed unless PyPI answers a clean 404 for this version."""
    import urllib.error
    import urllib.request
    try:
        urllib.request.urlopen(
            f"https://pypi.org/pypi/pyqcu/{ver}/json", timeout=20)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            print(f"OK: pyqcu {ver} is free on PyPI")
            return 0
        print(f"REFUSING: PyPI probe returned HTTP {error.code}, not a clean 404")
        return 1
    print(f"REFUSING: pyqcu {ver} already exists on PyPI; bump the version")
    return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true",
                        help="skip PyPI/RTD network probes")
    parser.add_argument("--check-version-free", action="store_true",
                        help="exit non-zero if this version is already on PyPI; "
                             "run this BEFORE building, because PyPI refuses a "
                             "second upload of an existing filename and a tarball "
                             "that differs from the published one under the same "
                             "version silently breaks immutability")
    parser.add_argument("--online", action="store_true",
                        help="include PyPI/RTD probes")
    parser.add_argument("--skip-sphinx", action="store_true")
    parser.add_argument(
        "--allow-skips", action="store_true",
        help="accept SKIPped checks (e.g. twine/Sphinx not installed); the "
             "default is a failing gate, because an unverified release is not "
             "a verified one")
    args = parser.parse_args(argv)
    ver = version()
    if args.check_version_free:
        return check_version_free(ver)
    check_version(ver)
    check_sdist(ver)
    check_bilingual()
    check_examples()
    if not args.skip_sphinx:
        check_sphinx()
    if args.online and not args.offline:
        check_pypi(ver)
        check_rtd(ver)
    failed = [name for name, ok, _ in RESULT if ok is False]
    skipped = [name for name, ok, _ in RESULT if ok is None]
    passed = len(RESULT) - len(failed) - len(skipped)
    suffix = f", {len(skipped)} skipped" if skipped else ""
    gate_ok = not failed and (not skipped or args.allow_skips)
    print(f"\n{passed}/{len(RESULT) - len(skipped)} checks passed{suffix}")
    print("gate: " + ("PASS" if gate_ok else "FAIL"))
    if failed:
        print("failed: " + ", ".join(failed))
        return 1
    if skipped and not args.allow_skips:
        print("skipped checks are fatal by default: " + ", ".join(skipped)
              + "; install the tool or pass --allow-skips to accept an "
              "unverified gate")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
