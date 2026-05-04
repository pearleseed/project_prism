#!/usr/bin/env python3
"""Generate checked-in OpenAPI and route reference artifacts."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
from pathlib import Path
import sys
from typing import Any, cast


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OPENAPI_PATH = PROJECT_ROOT / "docs" / "openapi.json"
REFERENCE_PATH = PROJECT_ROOT / "docs" / "api-reference.md"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail if generated artifacts differ from committed files",
    )
    args = parser.parse_args()

    schema = generate_schema()
    openapi_content = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    reference_content = generate_reference(schema)

    if args.check:
        return check_artifacts(openapi_content, reference_content)

    OPENAPI_PATH.parent.mkdir(parents=True, exist_ok=True)
    OPENAPI_PATH.write_text(openapi_content, encoding="utf-8")
    REFERENCE_PATH.write_text(reference_content, encoding="utf-8")
    print(f"Wrote {OPENAPI_PATH.relative_to(PROJECT_ROOT)}")
    print(f"Wrote {REFERENCE_PATH.relative_to(PROJECT_ROOT)}")
    return 0


def generate_schema() -> dict[str, Any]:
    from app.main import create_app

    return create_app().openapi()


def check_artifacts(openapi_content: str, reference_content: str) -> int:
    expected = {
        OPENAPI_PATH: openapi_content,
        REFERENCE_PATH: reference_content,
    }
    stale = [
        path.relative_to(PROJECT_ROOT)
        for path, content in expected.items()
        if not path.exists() or path.read_text(encoding="utf-8") != content
    ]

    if stale:
        print("OpenAPI artifacts are stale. Regenerate with:")
        print("  python scripts/generate_openapi.py")
        for path in stale:
            print(f"  - {path}")
        return 1

    print("OpenAPI artifacts are up to date.")
    return 0


def generate_reference(schema: dict[str, Any]) -> str:
    info = _string_mapping(schema.get("info"))
    version = info.get("version", "unknown") if info is not None else "unknown"
    lines = [
        "# API Reference",
        "",
        "Generated from `docs/openapi.json` by `scripts/generate_openapi.py`.",
        "",
        f"API version: `{version}`",
        "",
    ]

    paths = _string_mapping(schema.get("paths"))
    if paths is None:
        return "\n".join(lines) + "\n"

    for path, path_item in sorted(paths.items()):
        operations = _path_operations(path_item)
        if not operations:
            continue

        lines.extend([f"## `{str(path)}`", ""])
        for method, operation in sorted(operations):
            summary = operation.get("summary") or operation.get("operationId") or "Endpoint"
            tags = _string_list(operation.get("tags"))
            tag_text = f" Tags: {', '.join(str(tag) for tag in tags)}." if tags else ""
            lines.append(f"- `{method}`: {summary}.{tag_text}")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _string_mapping(value: object) -> Mapping[str, object] | None:
    if not isinstance(value, dict):
        return None
    return cast(Mapping[str, object], value)


def _path_operations(path_item: object) -> list[tuple[str, Mapping[str, object]]]:
    path_mapping = _string_mapping(path_item)
    if path_mapping is None:
        return []

    operations: list[tuple[str, Mapping[str, object]]] = []
    for method, operation in path_mapping.items():
        if method not in {"delete", "get", "patch", "post", "put"}:
            continue
        operation_mapping = _string_mapping(operation)
        if operation_mapping is not None:
            operations.append((method.upper(), operation_mapping))
    return operations


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value]


if __name__ == "__main__":
    raise SystemExit(main())
