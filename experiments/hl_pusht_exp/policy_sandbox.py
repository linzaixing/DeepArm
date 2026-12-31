"""Standalone policy AST sandbox (no gym_pusht dependency, safe for 3D MuJoCo env)."""
from __future__ import annotations

import ast
import math

_SAFE_IMPORT_NAMES = {"math"}


def _safe_import(name, *args, **kwargs):
    if name == "math":
        return math
    raise ImportError(f"import not allowed in policy sandbox: {name}")


SAFETY_BUILTINS = {
    "__import__": _safe_import,
    "abs": abs, "min": min, "max": max, "sum": sum, "len": len,
    "range": range, "enumerate": enumerate, "zip": zip, "float": float,
    "int": int, "bool": bool, "round": round, "pow": pow, "divmod": divmod,
    "sorted": sorted, "any": any, "all": all, "list": list, "dict": dict,
    "tuple": tuple, "set": set, "print": lambda *a, **k: None,
    "isinstance": isinstance, "Exception": Exception, "ValueError": ValueError,
}

FORBIDDEN_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "globals", "locals",
    "vars", "getattr", "setattr", "delattr", "input", "breakpoint", "exit",
    "quit", "memoryview", "bytearray", "type", "object", "super", "classmethod",
    "staticmethod", "property", "help", "dir", "id", "hash", "repr",
}


def validate_ast(tree: ast.Module, max_lines: int = 360, source: str = "") -> None:
    if source and len(source.splitlines()) > max_lines:
        raise ValueError("policy exceeds line limit")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = ([a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import)
                    else [(node.module or "").split(".")[0]])
            for m in mods:
                if m not in _SAFE_IMPORT_NAMES:
                    raise ValueError(f"forbidden import: {m}")
        elif isinstance(node, ast.While):
            raise ValueError("while loops forbidden")
        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES or node.id.startswith("__"):
                raise ValueError(f"forbidden name: {node.id}")
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") or node.attr in FORBIDDEN_NAMES:
                raise ValueError(f"forbidden attribute: {node.attr}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id == "range":
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and abs(arg.value) > 500:
                        raise ValueError("range constant too large")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "policy" for n in tree.body):
        raise ValueError("module must define policy(obs, history, params)")


def load_policy(code: str):
    tree = ast.parse(code)
    validate_ast(tree, source=code)
    namespace = {"__builtins__": dict(SAFETY_BUILTINS), "math": math}
    exec(compile(tree, "<policy>", "exec"), namespace)
    fn = namespace.get("policy")
    if not callable(fn):
        raise ValueError("policy not callable")
    defaults = namespace.get("DEFAULT_PARAMS")
    return fn, (dict(defaults) if isinstance(defaults, dict) else None)
