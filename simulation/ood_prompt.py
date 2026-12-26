"""Per-run language overrides, separate from the released scene and physical goal."""
from dataclasses import dataclass
import json
import os
import unicodedata


def validate_prompt(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError('自定义指令不能为空。')
    if len(text.splitlines()) != 1 or any(unicodedata.category(c) in ('Cc', 'Cs') for c in text):
        raise ValueError('每条指令请写在一行内，不含控制字符。多条指令可重复 -p 或使用 --prompt-file。')
    # The local observation protocol reserves 8192 bytes for JSON including the robot state.
    if len(json.dumps(text).encode()) > 7000:
        raise ValueError('指令过长，超过本地策略请求的长度限制，请缩短后重试。')
    return text


@dataclass(frozen=True)
class Instruction:
    text: str
    number: int | None = None
    scored: bool = True

    def root(self, runs):
        return runs if self.number is None else runs / f'prompt-{self.number:02d}'

    def metadata(self, original):
        if self.number is None:
            return {}
        return dict(prompt_id=self.number, prompt=self.text, original_prompt=original,
                    prompt_source='custom', scored=self.scored)


def resolve(runs, task, target, index, original):
    """Only a launcher-selected entry in this run's plan can replace the instruction."""
    value = os.getenv('SSD_VLA_PROMPT_ID') if os.getenv('SSD_VLA_WORKSTATION') == '1' else None
    if value is None:
        return Instruction(original)
    plan = json.loads((runs / 'plan.json').read_text(encoding='utf-8'))
    number = int(value)
    if (target not in plan['conditions'].get(task, ()) or index not in plan['indices'][task]
            or number not in range(1, len(plan['prompts']) + 1) or type(plan['scored']) is not bool):
        raise ValueError('自定义指令或场景与本次运行计划不符。')
    return Instruction(validate_prompt(plan['prompts'][number - 1]), number, plan['scored'])
