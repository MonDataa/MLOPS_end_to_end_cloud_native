"""Check that Helm executes packaged code without installing dependencies at runtime."""

from __future__ import annotations

from pathlib import Path


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    templates = root / "helm" / "shared-volume" / "templates"
    bad = [str(path.name) for path in templates.glob("*.yaml")
           if "pip install" in path.read_text(encoding="utf-8")
           or "/shared/apps/" in path.read_text(encoding="utf-8")]
    if bad:
        print("Runtime dependencies or mounted code found in: " + ", ".join(bad))
        return 1
    print("Helm templates use packaged application code")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
