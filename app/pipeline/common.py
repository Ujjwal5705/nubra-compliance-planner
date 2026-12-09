import json
import re
from functools import cache
from pathlib import Path
from string import Template


@cache
def _template(prompts_dir: Path, name: str) -> tuple[Template, Template]:
    system, _, user = (prompts_dir / f"{name}.txt").read_text(encoding="utf-8").partition("=== USER ===")
    return Template(system.strip()), Template(user.strip())


def render(prompts_dir: Path, name: str, **values) -> list[dict]:
    system, user = _template(prompts_dir, name)
    return [{"role": "system", "content": system.safe_substitute(values)},
            {"role": "user", "content": user.safe_substitute(values)}]


def parse_json(text: str) -> dict:
    """Models wrap JSON in prose or ``` fences. Take the outermost {...}. Raises ValueError."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)  # reasoning models
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("no JSON object in model output")
    data = json.loads(text[start : end + 1])
    if not isinstance(data, dict):
        raise ValueError("model output is not a JSON object")  # noqa: TRY004  callers catch ValueError
    return data
