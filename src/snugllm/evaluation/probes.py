"""Task fixtures and bounded, side-effect-free scoring for generation probes."""
from __future__ import annotations

import ast
import hashlib
import json
import operator
from pathlib import Path

PROBE_KINDS = ("text", "json", "tool", "code", "vision", "long_context")
MAX_IMAGE_BYTES = 20 * 1024 * 1024
MAX_CONTEXT_TOKENS = 131072
_NUMBER_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
_COMPARISONS = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
                ast.Gt: operator.gt, ast.GtE: operator.ge}


def image_bytes(path: Path) -> bytes:
    with path.open("rb") as source:
        raw = source.read(MAX_IMAGE_BYTES + 1)
    if not raw or len(raw) > MAX_IMAGE_BYTES:
        raise ValueError("Vision fixture must be nonempty and at most 20 MiB.")
    return raw


def load_probe(record: dict, directory: Path) -> dict:
    """Validate an opt-in probe. Legacy prompt/expect probes retain their shape."""
    kind = record.get("kind", "text")
    prompt = record.get("prompt")
    if kind not in PROBE_KINDS or not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("expected a nonempty prompt with a recognized probe kind")
    fields = {"kind", "prompt", "expect"}
    expected = record.get("expect")
    parsed = {"prompt": prompt.strip()}
    if "kind" in record:
        parsed["kind"] = kind
    if kind in {"text", "vision", "long_context"}:
        if not isinstance(expected, list) or not expected or any(
            not isinstance(value, str) or not value.strip() for value in expected
        ):
            raise ValueError("expected one or more nonempty answer strings")
        parsed["expect"] = [answer.strip() for answer in expected]
    elif kind == "json":
        if "expect" not in record:
            raise ValueError("JSON fixture needs an expected JSON value")
        parsed["expect"] = expected
    elif kind == "tool":
        if (not isinstance(expected, dict) or set(expected) != {"name", "arguments"}
                or not isinstance(expected["name"], str) or not expected["name"].strip()
                or not isinstance(expected["arguments"], dict)):
            raise ValueError("expected a tool name and an arguments object")
        parsed["expect"] = expected
    elif kind == "code":
        fields = {"kind", "prompt", "function", "cases"}
        name, cases = record.get("function"), record.get("cases")
        if not isinstance(name, str) or not name.isidentifier() or not isinstance(cases, list) or not 1 <= len(cases) <= 32:
            raise ValueError("code fixture needs a function name and 1 to 32 cases")
        if any(not isinstance(case, dict) or set(case) != {"args", "expect"} or not isinstance(case["args"], list)
               for case in cases):
            raise ValueError("each code fixture case needs an args array and an expected result")
        parsed.update(function=name, cases=cases)
    if kind == "vision":
        fields.add("image")
        name = record.get("image")
        if not isinstance(name, str) or not name.strip() or Path(name).is_absolute():
            raise ValueError("vision fixture needs a relative image path")
        root = directory.resolve()
        image = (root / name).resolve()
        if root not in image.parents or image.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"} or not image.is_file():
            raise ValueError("vision fixture needs a PNG, JPEG, or WebP file inside the holdout directory")
        parsed.update(image=Path(name).as_posix(), image_sha256=hashlib.sha256(image_bytes(image)).hexdigest(),
                      _image_path=str(image))
    if kind == "long_context":
        fields.add("min_prompt_tokens")
        minimum = record.get("min_prompt_tokens")
        if type(minimum) is not int or not 1 <= minimum <= MAX_CONTEXT_TOKENS:
            raise ValueError(f"long-context fixture needs min_prompt_tokens in 1..{MAX_CONTEXT_TOKENS}")
        parsed["min_prompt_tokens"] = minimum
    if set(record) - fields:
        raise ValueError(f"unexpected fields for {kind} probe")
    return parsed


def _strict_json(text: str):
    def object_pairs(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate JSON object key")
        return result

    def reject_constant(value):
        raise ValueError(f"invalid JSON constant {value}")

    return json.loads(text, object_pairs_hook=object_pairs, parse_constant=reject_constant)


def _json_equal(left, right) -> bool:
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_json_equal(a, b) for a, b in zip(left, right))
    return left == right


def _expression(node: ast.AST, values: dict):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float, str, bool, type(None)):
        return node.value
    if isinstance(node, ast.Name):
        return values[node.id]
    if isinstance(node, ast.IfExp):
        branch = node.body if _expression(node.test, values) else node.orelse
        return _expression(branch, values)
    if isinstance(node, ast.List):
        return [_expression(item, values) for item in node.elts]
    if isinstance(node, ast.Subscript):
        container = _expression(node.value, values)
        key = _expression(node.slice, values)
        return container[key]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return not _expression(node.operand, values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        value = _expression(node.operand, values)
        if type(value) in (int, float):
            return -value
    if isinstance(node, ast.BinOp) and type(node.op) in _NUMBER_OPS:
        left, right = _expression(node.left, values), _expression(node.right, values)
        if all(type(value) in (int, float) and abs(value) <= 10**12 for value in (left, right)):
            return _NUMBER_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARISONS:
        return _COMPARISONS[type(node.ops[0])](_expression(node.left, values), _expression(node.comparators[0], values))
    raise ValueError(f"unsupported expression: {type(node).__name__}")


def _code_matches(probe: dict, text: str) -> bool:
    if len(text) > 4096:
        return False
    if text.startswith("```python\n") and text.endswith("\n```"):
        text = text[len("```python\n") : -len("\n```")]
    script = ast.parse(text)
    if len(script.body) != 1 or not isinstance(fn := script.body[0], ast.FunctionDef):
        return False
    args = fn.args
    if (fn.name != probe["function"] or fn.decorator_list or args.posonlyargs or args.vararg or args.kwarg
            or args.kwonlyargs or args.defaults or fn.returns or any(arg.annotation for arg in args.args)
            or len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return) or fn.body[0].value is None):
        return False
    expr = fn.body[0].value
    supported = (ast.Constant, ast.Name, ast.Load, ast.IfExp, ast.List, ast.Subscript, ast.UnaryOp, ast.Not,
                 ast.USub, ast.BinOp, ast.Compare, *_NUMBER_OPS, *_COMPARISONS)
    nodes = list(ast.walk(expr))
    if len(nodes) > 128 or not all(isinstance(node, supported) for node in nodes):
        return False
    for case in probe["cases"]:
        if len(case["args"]) != len(args.args):
            return False
        result = _expression(expr, dict(zip((arg.arg for arg in args.args), case["args"])))
        if not _json_equal(result, case["expect"]):
            return False
    return True


def matches_probe(probe: dict, output: str) -> bool:
    kind = probe.get("kind", "text")
    try:
        if kind in {"json", "tool"}:
            return _json_equal(_strict_json(output), probe["expect"])
        if kind == "code":
            return _code_matches(probe, output.strip())
        return any(answer.lower() in output.lower() for answer in probe["expect"])
    except (ValueError, SyntaxError, LookupError, ArithmeticError, TypeError, RecursionError):
        return False
