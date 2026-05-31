from pathlib import Path

from code.lib.config import PROMPTS_DIR


def load_prompt_template(name: str, prompts_dir: Path = PROMPTS_DIR) -> str:
    path = prompts_dir / f"{name}.txt"
    if not path.is_file():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8")


def render_prompt(
    template: str,
    *,
    serial_number: str,
    examination_method: str,
    mr_findings: str,
    question: str,
    negation_note: str = "",
    question_block: str | None = None,
) -> str:
    if question_block is None:
        question_block = f"{negation_note}Question: {question}" if negation_note else f"Question: {question}"
    return template.format(
        serial_number=serial_number,
        examination_method=examination_method,
        mr_findings=mr_findings,
        question=question,
        negation_note=negation_note,
        question_block=question_block,
    )
