import json


BOOKSHELF_ALIASES = {
    "bookshelf_west": ("正对面书架", "朝向我的书架", "前面的书架", "最里面书架"),
    "bookshelf_south": ("左边书架", "左侧书架", "我左手边的书架"),
    "bookshelf_north": ("右边书架", "右侧书架", "我右手边的书架"),
}
SHELF_ALIASES = {
    "space_350_lower": ("最下面隔间", "底部隔间", "第一层"),
    "space_350_middle": ("中间隔间", "中部隔间", "第二层"),
    "space_350_upper": ("最上面隔间", "顶部隔间", "第三层"),
}
SHELF_ORDER = ("space_350_lower", "space_350_middle", "space_350_upper")
COLOR_ALIASES = {
    "red": "红色",
    "orange": "橙色",
    "yellow": "黄色",
    "green": "绿色",
    "cyan": "青色",
    "blue": "蓝色",
    "purple": "紫色",
    "white": "白色",
}
SIZE_ALIASES = {"large": "大篇幅", "small": "小篇幅"}
FRAME_DESCRIPTION = "用户从+X朝-X看;west=正对面,south=左,north=右;row按面对书架从左到右"
SHELF_DESCRIPTION = "三个隔间净空均为350mm;350_lower=底/一层;350_middle=中/二层;350_upper=顶/三层"


def books_in_row(objects, bookshelf, shelf):
    row = sorted(
        [
            item
            for item in objects
            if item["kind"] == "book" and item.get("graspable", True) and item["bookshelf"] == bookshelf and item["shelf"] == shelf
        ],
        key=lambda item: item["row_index"],
    )
    for book_index, item in enumerate(row, 1):
        item["book_row_index"] = book_index
        item["book_row_count"] = len(row)
    return row


def get_object(objects, object_id):
    return next(item for item in objects if item["name"] == object_id)


def compact_book(item):
    result = {
        "id": item["name"],
        "row": item["book_row_index"],
        "color": COLOR_ALIASES[item["color"]],
        "h": item["height"] * 1000,
        "t": item["width"] * 1000,
        "d": item["depth"] * 1000,
        "kg": item["mass"],
        "size": SIZE_ALIASES[item["size_class"]],
    }
    if item["title"] is not None:
        result["title"] = item["title"]
    return result


def scene_context(objects, bookshelf, shelf, current_target=None, awaiting_confirmation=False, include_neighbors=False):
    row = books_in_row(objects, bookshelf, shelf)
    context = {
        "frame": FRAME_DESCRIPTION,
        "shelves": SHELF_DESCRIPTION,
        "bookshelf": bookshelf,
        "shelf": shelf,
        "row_count": len(row),
        "books": [compact_book(item) for item in row],
        "units": "h=高度mm,t=书脊厚度mm,d=书深mm,kg=质量千克；均为场景精确值",
        "current_target": current_target,
        "awaiting_confirmation": awaiting_confirmation,
    }
    if include_neighbors and row:
        current = get_object(objects, current_target) if current_target else row[0]
        row_index = current["book_row_index"]
        neighbors = {}
        for neighbor_shelf in SHELF_ORDER:
            if neighbor_shelf == shelf:
                continue
            neighbor_row = books_in_row(objects, bookshelf, neighbor_shelf)
            neighbor = neighbor_row[min(row_index, len(neighbor_row)) - 1]
            neighbors[neighbor_shelf] = {
                "requested_row": row_index,
                "selected_row": neighbor["book_row_index"],
                "target_id": neighbor["name"],
            }
        context["shelf_neighbors"] = neighbors
    return context


def build_prompt(context, instruction):
    return (
        "你是中文书架抓取高层策略，只输出紧凑JSON。op:approach=移动待确认;"
        "confirm_grasp=确认抓取;adjust_target=确认前微调;reset=重选;request_clarification=歧义。"
        "确认仅awaiting_confirmation=true且current_target匹配时合法。\n"
        f"场景：{json.dumps(context, ensure_ascii=False, separators=(',', ':'))}\n"
        f"用户：{instruction}\n助手："
    )


def response_text(operation, **fields):
    return json.dumps({"op": operation, **fields}, ensure_ascii=False, separators=(",", ":"))


class DialogueState:
    def __init__(self):
        self.current_target = None
        self.awaiting_confirmation = False
        self.confirmed_target = None

    def reset(self):
        self.current_target = None
        self.awaiting_confirmation = False
        self.confirmed_target = None

    def apply(self, prediction):
        if isinstance(prediction, str):
            prediction = json.loads(prediction)
        operation = prediction.get("op")
        target = prediction.get("target_id")
        if operation == "reset":
            self.reset()
        elif operation in ("approach", "adjust_target"):
            if not target:
                raise ValueError(f"{operation} 缺少 target_id")
            self.current_target = target
            self.awaiting_confirmation = True
            self.confirmed_target = None
        elif operation == "confirm_grasp":
            if not self.awaiting_confirmation or target != self.current_target:
                raise ValueError("确认前必须先移动到当前候选目标，且 target_id 必须一致")
            self.awaiting_confirmation = False
            self.confirmed_target = target
        elif operation == "request_clarification":
            if not prediction.get("candidate_ids"):
                raise ValueError("request_clarification 必须提供 candidate_ids")
        else:
            raise ValueError(f"未知操作: {operation}")
        return prediction
