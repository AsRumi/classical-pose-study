#!/usr/bin/env python3
"""VERIFY block + status JSON writer.

Every script ends by printing

    === VERIFY <step-id> ===
    status: PASS | WARN | FAIL
    <key>: <value>
    === END VERIFY ===

and writing the same content to <status_dir>/<step-id>.json.

status_dir = $ASKROOM_STATUS_DIR, else $ASKROOM_DRIVE/status, else ./status.

Library use:   from verify import emit;  emit("env.setup", "PASS", {"wheels": "cached"})
CLI (bash):    python scripts/common/verify.py emit --step env.setup --status PASS --kv wheels=cached
Parse pasted:  python scripts/common/verify.py parse < pasted.txt      (prints JSON)
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys
from pathlib import Path

VALID_STATUS = ("PASS", "WARN", "FAIL")
_HEADER = re.compile(r"^=== VERIFY (\S+) ===\s*$")
_FOOTER = "=== END VERIFY ==="


def status_dir() -> Path:
    if os.environ.get("ASKROOM_STATUS_DIR"):
        return Path(os.environ["ASKROOM_STATUS_DIR"])
    if os.environ.get("ASKROOM_DRIVE"):
        return Path(os.environ["ASKROOM_DRIVE"]) / "status"
    return Path("status")


def _fmt(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, separators=(",", ":"))
    if isinstance(value, float):
        return repr(value)
    return str(value).replace("\n", " ")


def _parse_value(text: str):
    text = text.strip()
    if text in ("true", "false"):
        return text == "true"
    if text and (text[0] in "[{" or re.fullmatch(r"-?\d+(\.\d*)?([eE][-+]?\d+)?|-?(inf|nan)", text)):
        try:
            return json.loads(text) if text[0] in "[{" else (int(text) if re.fullmatch(r"-?\d+", text) else float(text))
        except (ValueError, json.JSONDecodeError):
            pass
    return text


def format_block(step: str, status: str, data: dict | None = None) -> str:
    if status not in VALID_STATUS:
        raise ValueError(f"status must be one of {VALID_STATUS}, got {status!r}")
    if not re.fullmatch(r"\S+", step):
        raise ValueError(f"step id must not contain spaces: {step!r}")
    lines = [f"=== VERIFY {step} ===", f"status: {status}"]
    for key, value in (data or {}).items():
        if ":" in key or not key.strip() or key == "status":
            raise ValueError(f"bad key {key!r}")
        lines.append(f"{key}: {_fmt(value)}")
    lines.append(_FOOTER)
    return "\n".join(lines)


def emit(step: str, status: str, data: dict | None = None, out_dir: str | Path | None = None,
         stream=None) -> dict:
    """Print the VERIFY block and write <out_dir>/<step>.json. Returns the record."""
    block = format_block(step, status, data)
    stream = stream or sys.stdout
    print(block, file=stream, flush=True)
    record = {"step": step, "status": status,
              "utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "data": parse_blocks(block)[0]["data"]}
    out = Path(out_dir) if out_dir else status_dir()
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{step}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def parse_blocks(text: str) -> list[dict]:
    """Extract every VERIFY block from text (e.g. a pasted Colab output)."""
    blocks, cur = [], None
    for raw in text.splitlines():
        line = raw.rstrip("\r")
        m = _HEADER.match(line.strip())
        if m:
            cur = {"step": m.group(1), "status": None, "data": {}}
            continue
        if cur is None:
            continue
        if line.strip() == _FOOTER:
            if cur["status"] not in VALID_STATUS:
                raise ValueError(f"VERIFY {cur['step']}: missing/invalid status")
            blocks.append(cur)
            cur = None
            continue
        key, sep, value = line.partition(":")
        if not sep:
            continue
        key = key.strip()
        if key == "status":
            cur["status"] = value.strip()
        else:
            cur["data"][key] = _parse_value(value)
    return blocks


def _cli(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("emit")
    e.add_argument("--step", required=True)
    e.add_argument("--status", required=True, choices=VALID_STATUS)
    e.add_argument("--kv", nargs="*", default=[], help="key=value pairs")
    e.add_argument("--json-file", help="merge keys from this JSON object file")
    e.add_argument("--out-dir")
    sub.add_parser("parse")
    a = ap.parse_args(argv)
    if a.cmd == "parse":
        print(json.dumps(parse_blocks(sys.stdin.read()), indent=2))
        return 0
    data = {}
    if a.json_file:
        data.update(json.loads(Path(a.json_file).read_text(encoding="utf-8")))
    for kv in a.kv:
        k, sep, v = kv.partition("=")
        if not sep:
            ap.error(f"--kv expects key=value, got {kv!r}")
        data[k] = _parse_value(v)
    emit(a.step, a.status, data, a.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(_cli())
