"""Small, auditable corrections for explicit arm identity in single-arm tasks."""
import re

_ARM_TERM = re.compile(rb"\b(left|right)([\s-]+)(arm|hand)\b", re.IGNORECASE)


def correct_arm_language(language, side):
    """Align explicit arm/hand references with a trajectory's numeric active side."""
    if side not in ("left", "right"):
        raise ValueError("side must be 'left' or 'right'")
    updated, changed_frames, changed_terms = [], 0, 0
    for item in language:
        terms = 0

        def replace(match):
            nonlocal terms
            old = match.group(1)
            target = side.encode("ascii")
            if old.isupper():
                target = target.upper()
            elif old[:1].isupper():
                target = target.capitalize()
            if old.lower() == target.lower():
                return match.group(0)
            terms += 1
            return target + match.group(2) + match.group(3)

        fixed = _ARM_TERM.sub(replace, item)
        updated.append(fixed)
        changed_terms += terms
        changed_frames += int(fixed != item)
    return updated, changed_frames, changed_terms
