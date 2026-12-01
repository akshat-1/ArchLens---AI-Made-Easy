"""Surgical config value patches (YAML / TOML / JSON).

Only the scalar token being edited changes. Comments, key order, quoting and the other lines
stay byte-for-byte identical:

* YAML: ruamel.yaml (round-trip) locates the value token, then the text is spliced.
* TOML: tomlkit, which preserves formatting by design.
* JSON: the value token on the key's line is spliced.
"""

from __future__ import annotations

import io
import json
import re
from typing import Any

from archlens.editor import EditError


def _keys(path: str) -> list[str | int]:
    return [int(p) if p.isdigit() else p for p in path.split(".") if p != ""]


def yaml_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, int | float):
        return repr(value) if isinstance(value, float) else str(value)
    if isinstance(value, str):
        plain = re.fullmatch(r"[A-Za-z_][\w./-]*", value) and value.lower() not in (
            "true", "false", "yes", "no", "on", "off", "null", "none", "~")
        return value if plain else json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(yaml_scalar(v) for v in value) + "]"
    raise EditError(f"unsupported config value {value!r}")


def _scalar_end(line: str, start: int) -> int:
    """End column of a YAML scalar token starting at ``start`` (exclusive)."""
    if start < len(line) and line[start] in "\"'":
        q = line[start]
        i = start + 1
        while i < len(line):
            if line[i] == "\\" and q == '"':
                i += 2
                continue
            if line[i] == q:
                if q == "'" and i + 1 < len(line) and line[i + 1] == "'":
                    i += 2
                    continue
                return i + 1
            i += 1
        raise EditError("unterminated quoted scalar")
    if start < len(line) and line[start] in "[{":
        depth, i = 0, start
        while i < len(line):
            if line[i] in "[{":
                depth += 1
            elif line[i] in "]}":
                depth -= 1
                if depth == 0:
                    return i + 1
            i += 1
        raise EditError("multi-line flow collections are not editable")
    m = re.search(r"\s+#", line[start:])
    end = start + m.start() if m else len(line)
    return len(line[:end].rstrip())


def patch_yaml(text: str, key_path: str, value: Any) -> str:
    from ruamel.yaml import YAML

    y = YAML(typ="rt")
    data = y.load(io.StringIO(text))
    keys = _keys(key_path)
    node = data
    for k in keys[:-1]:
        try:
            node = node[k]
        except (KeyError, IndexError, TypeError) as e:
            raise EditError(f"config key {key_path!r} not found") from e
    last = keys[-1]
    try:
        cur = node[last]
        line0, col0 = node.lc.value(last) if isinstance(last, str) else node.lc.item(last)
    except (KeyError, IndexError, TypeError, AttributeError) as e:
        raise EditError(f"config key {key_path!r} not found") from e
    if isinstance(cur, dict | list) and not isinstance(value, list):
        raise EditError(f"config key {key_path!r} is a mapping/sequence, not a scalar")
    lines = text.splitlines(keepends=True)
    raw = lines[line0]
    body = raw.rstrip("\r\n")
    nl = raw[len(body):]
    end = _scalar_end(body, col0)
    lines[line0] = body[:col0] + yaml_scalar(value) + body[end:] + nl
    out = "".join(lines)
    # Re-parse to prove the edit landed and nothing else moved.
    check = YAML(typ="safe").load(io.StringIO(out))
    for k in keys:
        check = check[k]
    if check != value and not (isinstance(value, float) and isinstance(check, int | float) and float(check) == value):
        raise EditError(f"YAML patch for {key_path!r} did not round-trip ({check!r} != {value!r})")
    return out


def patch_toml(text: str, key_path: str, value: Any) -> str:
    import tomlkit

    doc = tomlkit.parse(text)
    keys = _keys(key_path)
    node: Any = doc
    for k in keys[:-1]:
        try:
            node = node[k]
        except (KeyError, IndexError) as e:
            raise EditError(f"config key {key_path!r} not found") from e
    if keys[-1] not in node:
        raise EditError(f"config key {key_path!r} not found")
    node[keys[-1]] = value
    return tomlkit.dumps(doc)


def patch_json(text: str, key_path: str, value: Any, line: int | None) -> str:
    keys = _keys(key_path)
    last = keys[-1]
    if not isinstance(last, str):
        raise EditError("JSON list items are not editable")
    lines = text.splitlines(keepends=True)
    cands = [line - 1] if line else range(len(lines))
    pat = re.compile(r'("' + re.escape(last) + r'"\s*:\s*)(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|true|false|null|"(?:[^"\\]|\\.)*")')
    for i in cands:
        if 0 <= i < len(lines) and pat.search(lines[i]):
            lines[i] = pat.sub(lambda m: m.group(1) + json.dumps(value), lines[i], count=1)
            out = "".join(lines)
            node: Any = json.loads(out)
            for k in keys:
                node = node[k]
            if node != value:
                raise EditError(f"JSON patch for {key_path!r} did not round-trip")
            return out
    raise EditError(f"config key {key_path!r} not found on the expected line")


def patch_config(rel: str, text: str, key_path: str, value: Any, line: int | None = None) -> str:
    if rel.endswith((".yaml", ".yml")):
        return patch_yaml(text, key_path, value)
    if rel.endswith(".toml"):
        return patch_toml(text, key_path, value)
    if rel.endswith(".json"):
        return patch_json(text, key_path, value, line)
    raise EditError(f"unsupported config file {rel}")
