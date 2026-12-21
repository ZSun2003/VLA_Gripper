"""OpenVLA semantic actions. No object IDs, row selection or extracted constraints in the text input."""
import json
import re

from VLA.reader_inputs import RACKS, LEVELS, COLOR_ALIASES

V6 = "reader_v6"


def slot_prompt(text, waiting):
    state = "已到位" if waiting else "未到位"
    return ("中文取书。输出JSON。title书名，position书架层方向序号，color书架层方向颜色，"
            "left左移，right右移，yes批准，wait暂停，cancel取消。"
            f"\n状态：{state}\n用户：{text}\n助手：")


def response(op, value=None):
    obj = {"op": op}
    if value is not None:
        obj["value"] = value
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def decide(slots, reader, current):
    """Ground the model's *own* slots. Never read the utterance or the guard's candidate here."""
    from VLA.reader_language import Query, integer, norm
    shelf = reader.shelf
    ask = {"op": "request_clarification"}
    op = slots.get("op")
    value = slots.get("value", "")
    if not isinstance(value, str):
        return {}
    if op == "cancel":
        return {"op": "reset"}
    if op == "wait":
        return ask
    if op in ("yes", "left", "right"):
        if not current or current in shelf.paused:
            return ask
        if op == "yes":
            return {"op": "confirm_grasp", "target_id": current}
        neighbor = shelf.neighbor(current, -1 if op == "left" else 1)
        if not neighbor or neighbor in shelf.paused:
            return ask
        return dict(op="adjust_target", target_id=neighbor, requires_confirmation=True,
                    adjustment=f"adjust_{op}_1")
    if op == "title" and norm(value):
        q = Query(title=norm(value))
    elif op in ("position", "color"):
        hit = re.fullmatch(r"(正面|左侧|右侧)(上层|中层|下层)(左|右|无)(.+)", value)
        if not hit:
            return {}
        rack, level, side, tail = hit.groups()
        q = Query(rack="bookshelf_" + next(k for k, v in RACKS.items() if v == rack),
                  level=next(k for k, v in LEVELS.items() if v == level),
                  side="" if side == "无" else side)
        if op == "position":
            q.count = integer(tail)
            if q.count < 1 or not q.side:
                return {}
        else:
            q.color = next((k for k, v in COLOR_ALIASES.items() if v == tail), "")
            if not q.color:
                return {}
            q.extreme = bool(q.side)
    else:
        return {}
    books, reason = reader.locate(q)
    if reason:
        return ask
    return dict(op="approach", target_id=books[0]["name"], requires_confirmation=True)


def bind_reference(slots, reader, text, generated):
    """Resolve the predicted reference type using literal spans, without granting approval.

    Only the branch selected by the VLA is available. In particular, a generated
    'title' cannot turn into a movement, permission to grasp, or a cancellation.
    The independent dialogue guard still decides whether the proposal is usable.
    """
    from VLA.reader_language import extract
    kind = slots.get("op")
    if kind not in ("title", "position", "color") or not 0 < len(text) <= 160:
        return generated
    # Use this turn alone. Unresolved references need the separate dialogue state.
    query, error = extract(text, reader.shelf)
    if error or query.conflict:
        return generated
    if kind == "title":
        if not query.title:
            return generated
    else:
        if query.title or not query.level or not query.rack:
            return generated
        if (kind == "color") != bool(query.color):
            return generated
        if kind == "position" and not query.side:
            return generated
    books, reason = reader.locate(query)
    if reason:
        return dict(op="request_clarification")
    return dict(op="approach", target_id=books[0]["name"], requires_confirmation=True)
