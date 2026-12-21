"""The two opt-in demonstrations. Never infer approval from the displayed prompt."""

import re

from VLA.reader_language import norm

# Utterance, expected operation, prior selection, expected target.
TURNS = (
    ("我想要正面书架的，嗯，最顶层左边的蓝色的书", "approach", None, "object_028"),
    ("不是这本，往左移一本", "adjust_target", "object_028", "object_027"),
    ("对的，就是这本", "confirm_grasp", "object_027", "object_027"),
    ("我想要泛函分析这本书", "approach", None, "object_057"),
    ("算了，还是看看量子力学吧", "approach", "object_057", "object_106"),
    ("确定", "confirm_grasp", "object_106", "object_106"),
)
TITLES = {
    "object_028": "高老头",
    "object_027": "马克思传",
    "object_057": "泛函分析",
    "object_106": "量子力学",
}
EXTRA_APPROVALS = frozenset(("对的就是这本", "确定"))
EDGE = "object_028-object_027"

# Full-utterance matches only. Do not use a fuzzy title or filler repair for consent.
_FORMS = (
    r"我想要正面(?:的)?书架(?:的)?(?:嗯+|恩+|呃+|等|额+)?最[顶上]层左边的蓝色的?书",
    r"不是这本(?:往|望|向)左(?:移|移动)(?:一|1)本",
    r"对的就是这本",
    r"我想要泛函分析这本书",
    r"算了还是看看量子力学吧",
    r"确定",
)


def utterance(step, text):
    if not 0 <= step < len(TURNS) or re.search("[?？]", text):
        return False
    return bool(re.fullmatch(_FORMS[step], norm(text)))


def recognized(step, result):
    """Only correct a homophone in an explicit leftward adjustment."""
    cmd = result["command"]
    if not utterance(step, cmd):
        return None
    if TURNS[step][1] == "confirm_grasp":
        if (
            not result.get("affirmed")
            or cmd != result["text"]
            or not utterance(step, result.get("approval_check", ""))
        ):
            return None
    elif result.get("affirmed"):
        return None
    return (
        cmd.replace("望左", "往左").replace("左移动", "左移").replace("移1本", "移一本")
        if step == 1
        else cmd
    )


def position(text, q, shelf):
    """Under the agreed demo convention, use the middle cyan spine in the left half."""
    if not utterance(0, text) or (q.color, q.side, q.count) != ("blue", "左", 0):
        return None
    row = shelf.rows.get((q.rack, q.level), [])
    left = row[: len(row) // 2]
    group = [b for b in left if b["color"] == "cyan"]
    if len(group) != 3 or any(b["color"] == "blue" for b in left):
        return None
    return group[1]
