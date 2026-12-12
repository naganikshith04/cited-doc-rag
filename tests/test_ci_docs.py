"""CI, README, web-project and dependency checks (no network, no Node needed)."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")


def pinned(lines):
    return {l.strip() for l in lines if l.strip() and not l.startswith("#")}


def test_requirements_are_exactly_pinned_and_match_pyproject():
    req = pinned((ROOT / "requirements.txt").read_text().splitlines())
    assert req and all("==" in r for r in req)
    names = {r.split("==")[0] for r in req}
    assert {"faiss-cpu", "fastapi", "uvicorn", "ollama", "numpy", "httpx", "pypdf", "pytest"} <= names
    expected = {
        "faiss-cpu==1.16.1", "fastapi==0.168.0", "uvicorn==0.56.0", "ollama==0.6.5",
        "numpy==2.5.5", "httpx==0.29.0", "pypdf==7.3.1", "pytest==9.2.0",
    }
    assert req == expected
    pyproject = (ROOT / "pyproject.toml").read_text()
    for r in expected - {"pytest==9.2.0"}:
        assert f'"{r}"' in pyproject
    assert '"pytest==9.2.0"' in pyproject and 'requires-python = ">=3.12"' in pyproject


def test_workflow_parses_as_yaml_with_lint_and_typecheck_steps():
    yaml = pytest.importorskip("yaml")
    doc = yaml.safe_load((ROOT / ".github" / "workflows" / "ci.yml").read_text())
    assert set(doc["jobs"]) == {"python", "web", "eval-smoke"}
    for name, job in doc["jobs"].items():
        assert job["runs-on"] == "ubuntu-latest", name
        assert all("uses" in s or "run" in s for s in job["steps"]), name
    py_runs = [s["run"] for s in doc["jobs"]["python"]["steps"] if "run" in s]
    assert any(r.startswith("ruff check") for r in py_runs)
    assert any("ruff==" in r for r in py_runs)
    web_runs = [s["run"] for s in doc["jobs"]["web"]["steps"] if "run" in s]
    assert "npx tsc --noEmit" in web_runs
    assert (ROOT / "web" / "tsconfig.json").exists()
    assert "ruff==" in (ROOT / "pyproject.toml").read_text()


def test_workflow_has_the_three_jobs():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "\n  python:" in ci and "\n  web:" in ci and "\n  eval-smoke:" in ci
    assert 'python-version: "3.12"' in ci and "python -m pytest" in ci
    assert "cache: pip" in ci and "~/.npm" in ci
    assert "npm test" in ci and "npm run build" in ci and "eval.run --offline" in ci
    assert "upload-artifact" in ci
    assert "OLLAMA" not in ci  # CI never talks to a model


def test_readme_sections_and_badge():
    for heading in ("## What it does", "## Quickstart", "## Architecture", "## Beyond the original", "## Evaluation", "## Limitations"):
        assert heading in README
    assert "Built with AI assistance." in README
    assert "![tests]" in README and "![eval]" not in README


def test_readme_make_targets_exist():
    makefile = (ROOT / "Makefile").read_text()
    targets = set(re.findall(r"^([a-z]+):", makefile, re.M))
    for name in set(re.findall(r"`make ([a-z]+)`", README)):
        assert name in targets, name
    assert {"test", "eval", "serve", "web"} <= targets


def test_readme_relative_links_resolve():
    for link in re.findall(r"\]\((?!https?:|#|mailto:)([^)\s]+)\)", README):
        assert (ROOT / link.split("#")[0]).exists(), link


def test_readme_numbers_trace_to_a_results_file():
    section = README.split("## Evaluation", 1)[1].split("\n## ", 1)[0]
    figures = set(re.findall(r"\d+\.\d%", section))
    results = sorted(p for p in (ROOT / "eval" / "results").glob("*.json") if not p.name.startswith("smoke"))
    if not results:
        assert not figures, "README quotes figures but no committed results file exists"
        assert "added after the first real run" in section
        return
    md = (ROOT / "eval" / "results" / "results.md").read_text(encoding="utf-8")
    for fig in figures:
        assert fig in md, fig


def test_web_project_is_pinned_and_safe():
    pkg = json.loads((ROOT / "web" / "package.json").read_text())
    for section in ("dependencies", "devDependencies"):
        for name, version in pkg.get(section, {}).items():
            assert re.fullmatch(r"\d+\.\d+\.\d+", version), (name, version)
    assert pkg["dependencies"]["next"] == "16.5.1" and pkg["dependencies"]["react"] == "19.3.1"
    assert "test" in pkg["scripts"] and "build" in pkg["scripts"]
    for path in (ROOT / "web").rglob("*"):
        if path.suffix in {".js", ".jsx", ".ts", ".tsx"} and "node_modules" not in path.parts and ".next" not in path.parts:
            assert "dangerouslySetInnerHTML" not in path.read_text(encoding="utf-8").replace(
                "Never use dangerouslySetInnerHTML", ""
            ), path
            assert "http://fonts" not in path.read_text(encoding="utf-8")


def test_web_design_tokens_and_empty_state_copy():
    css = (ROOT / "web" / "app" / "globals.css").read_text()
    for token in ("--bg: #04060D", "--accent: #7EE0B5", "--accent2: #F2B35E", "prefers-reduced-motion"):
        assert token in css
    page = "".join(p.read_text(encoding="utf-8") for p in (ROOT / "web" / "components").glob("*.tsx"))
    assert "Load a document." in page and "Everything stays on this machine." in page
    assert (ROOT / "web" / "lib" / "helpers.test.js").exists()
