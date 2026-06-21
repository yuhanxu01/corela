from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

try:
    from pylatexenc.latexwalker import LatexWalker, LatexWalkerError
except Exception:  # pragma: no cover
    LatexWalker = None
    LatexWalkerError = Exception


TOKEN_RE = re.compile(
    r"\\(?:[a-zA-Z]+|.)"
    r"|[{}()\[\]^_&|]"
    r"|\d+(?:\.\d+)?"
    r"|[a-zA-Z]"
    r"|[^\s]"
)


@dataclass(frozen=True)
class SyntaxResult:
    ok: bool
    reasons: tuple[str, ...] = ()


def normalize_latex(text: object) -> str:
    if not isinstance(text, str):
        return ""
    text = text.replace("<|endoftext|>", "")
    text = re.sub(r"\$\$(.+?)\$\$", r"\\[\1\\]", text, flags=re.DOTALL)
    text = re.sub(r"\$(.+?)\$", r"\\(\1\\)", text, flags=re.DOTALL)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def latex_tokens(text: str) -> list[str]:
    return TOKEN_RE.findall(text or "")


def normalized_entropy(text: str) -> float:
    tokens = latex_tokens(text)
    if not tokens:
        return 0.0
    counts = Counter(tokens)
    probs = [count / len(tokens) for count in counts.values()]
    raw = -sum(p * math.log2(p) for p in probs if p > 0)
    max_h = math.log2(len(counts)) if len(counts) > 1 else 1.0
    return raw / max_h


def is_degenerate(text: str) -> bool:
    stripped = (text or "").strip()
    if len(stripped) < 3 or len(stripped) > 5000:
        return True
    tokens = latex_tokens(stripped)
    if len(tokens) < 3:
        return True
    if len(set(tokens)) == 1 and len(tokens) >= 3:
        return True
    return bool(re.fullmatch(r"^[0-9.+\-*/=<> ]+$", stripped))


def check_latex(text: str) -> SyntaxResult:
    text = normalize_latex(text)
    if is_degenerate(text):
        return SyntaxResult(False, ("degenerate_or_empty_output",))

    reasons: list[str] = []
    reasons.extend(_check_braces(text))
    reasons.extend(_check_left_right(text))
    reasons.extend(_check_environments(text))
    reasons.extend(_check_dangling_scripts(text))
    reasons.extend(_check_repetition(text))
    reasons.extend(_check_with_latexwalker(text))
    return SyntaxResult(not reasons, tuple(reasons))


def _check_braces(text: str) -> list[str]:
    stack: list[int] = []
    errors: list[str] = []
    escaped = False
    for ch in text:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            stack.append(1)
        elif ch == "}":
            if not stack:
                errors.append("unmatched_closing_brace")
            else:
                stack.pop()
    if stack:
        errors.append("unmatched_opening_brace")
    return errors


def _check_left_right(text: str) -> list[str]:
    stack: list[str] = []
    errors: list[str] = []
    for match in re.finditer(r"\\(left|right)\b", text):
        if match.group(1) == "left":
            stack.append("left")
        elif stack:
            stack.pop()
        else:
            errors.append("unmatched_right")
    if stack:
        errors.append("unmatched_left")
    return errors


def _check_environments(text: str) -> list[str]:
    stack: list[str] = []
    errors: list[str] = []
    for match in re.finditer(r"\\(begin|end)\{([^}]+)\}", text):
        kind, name = match.group(1), match.group(2).strip()
        if kind == "begin":
            stack.append(name)
        elif not stack:
            errors.append(f"unmatched_end:{name}")
        else:
            opened = stack.pop()
            if opened != name:
                errors.append(f"environment_mismatch:{opened}->{name}")
    errors.extend(f"unmatched_begin:{name}" for name in stack)
    return errors


def _check_dangling_scripts(text: str) -> list[str]:
    if re.search(r"(?<!\\)[_^]\s*$", text):
        return ["dangling_superscript_or_subscript"]
    return []


def _check_repetition(text: str, max_repeat: int = 4) -> list[str]:
    tokens = latex_tokens(text)
    if not tokens:
        return ["empty_token_stream"]
    run_token = tokens[0]
    run_len = 1
    for token in tokens[1:]:
        if token == run_token:
            run_len += 1
            if run_len > max_repeat:
                return [f"repeated_token:{token}"]
        else:
            run_token = token
            run_len = 1
    return []


def _check_with_latexwalker(text: str) -> list[str]:
    if LatexWalker is None:
        return []
    try:
        LatexWalker(text, tolerant_parsing=False).get_latex_nodes()
        return []
    except LatexWalkerError as exc:
        return [f"latex_parse_error:{exc}"]
    except Exception as exc:
        return [f"latex_parse_error:{exc}"]

