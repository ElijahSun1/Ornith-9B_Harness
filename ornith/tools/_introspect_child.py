"""Runs inside the *target* interpreter and reports ground truth about an
installed package. Kept as a separate file so a segfaulting or side-effecting
import cannot take the harness process down with it.

Usage: python _introspect_child.py <module> [dotted.symbol] [max_source_lines]
Emits a single JSON object on stdout.
"""

from __future__ import annotations

import importlib
import inspect
import json
import sys


def dist_version(module_name: str) -> str:
    from importlib import metadata

    top = module_name.split(".")[0]
    try:
        mapping = metadata.packages_distributions()
    except Exception:  # noqa: BLE001
        mapping = {}
    for dist in mapping.get(top, []) or []:
        try:
            return f"{dist}=={metadata.version(dist)}"
        except Exception:  # noqa: BLE001
            continue
    for candidate in (top, top.replace("_", "-")):
        try:
            return f"{candidate}=={metadata.version(candidate)}"
        except Exception:  # noqa: BLE001
            continue
    return "unknown"


def signature_of(obj) -> str:
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return "(signature unavailable)"


def describe(obj, name: str, max_source_lines: int) -> dict:
    kind = (
        "class"
        if inspect.isclass(obj)
        else "function"
        if inspect.isfunction(obj) or inspect.isbuiltin(obj)
        else "method"
        if inspect.ismethod(obj)
        else "module"
        if inspect.ismodule(obj)
        else type(obj).__name__
    )

    info: dict = {"name": name, "kind": kind, "repr": repr(obj)[:200]}

    if callable(obj) or inspect.isclass(obj):
        info["signature"] = f"{name}{signature_of(obj)}"

    doc = inspect.getdoc(obj)
    if doc:
        info["doc"] = doc[:4000]

    try:
        info["defined_in"] = f"{inspect.getsourcefile(obj)}:{inspect.getsourcelines(obj)[1]}"
    except (TypeError, OSError):
        pass

    if inspect.isclass(obj):
        members = []
        for attr, val in inspect.getmembers(obj):
            if attr.startswith("_") and attr != "__init__":
                continue
            if callable(val):
                members.append(f"{attr}{signature_of(val)}")
        info["methods"] = members[:60]

    if not inspect.isclass(obj) and (inspect.isfunction(obj) or inspect.ismethod(obj)):
        try:
            src = inspect.getsource(obj).splitlines()
            info["source"] = "\n".join(src[:max_source_lines])
            if len(src) > max_source_lines:
                info["source_truncated"] = len(src) - max_source_lines
        except (TypeError, OSError):
            pass

    return info


def main() -> int:
    module_name = sys.argv[1]
    symbol = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else ""
    max_source_lines = int(sys.argv[3]) if len(sys.argv) > 3 else 60

    result: dict = {
        "module": module_name,
        "python": sys.version.split()[0],
        "executable": sys.executable,
    }

    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:  # noqa: BLE001
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["installed"] = False
        print(json.dumps(result))
        return 0

    result["installed"] = True
    result["version"] = dist_version(module_name)
    result["module_file"] = getattr(mod, "__file__", None)

    if symbol:
        obj = mod
        walked = module_name
        for part in symbol.split("."):
            try:
                obj = getattr(obj, part)
            except AttributeError:
                available = [a for a in dir(obj) if not a.startswith("_")]
                result["error"] = (
                    f"{walked} has no attribute {part!r}. "
                    f"Available: {', '.join(sorted(available)[:40])}"
                )
                print(json.dumps(result))
                return 0
            walked += f".{part}"
        result["symbol"] = describe(obj, walked, max_source_lines)
    else:
        exported = getattr(mod, "__all__", None)
        names = list(exported) if exported else [n for n in dir(mod) if not n.startswith("_")]
        entries = []
        for n in sorted(names):
            try:
                val = getattr(mod, n)
            except AttributeError:
                continue
            if inspect.isclass(val):
                entries.append(f"class {n}{signature_of(val)}")
            elif callable(val):
                entries.append(f"def {n}{signature_of(val)}")
            else:
                entries.append(f"{n}: {type(val).__name__}")
        result["exports"] = entries[:200]
        result["uses_dunder_all"] = exported is not None

        try:
            import pkgutil

            if hasattr(mod, "__path__"):
                result["submodules"] = sorted(
                    m.name for m in pkgutil.iter_modules(mod.__path__)
                )[:100]
        except Exception:  # noqa: BLE001
            pass

    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
