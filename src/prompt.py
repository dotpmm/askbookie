import os
from pathlib import Path
from string import Template


def render_prompt(*, context: str, question: str) -> str:
    default_path = Path(__file__).with_name("answer_prompt.txt")
    path = Path(os.getenv("ANSWER_PROMPT_PATH") or default_path)
    return Template(path.read_text(encoding="utf-8")).substitute(context=context, question=question)
