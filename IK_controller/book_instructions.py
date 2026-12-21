def resolve_instruction_target(instruction, objects):
    text = str(instruction).strip()
    if not text:
        raise ValueError("书名指令不能为空")
    books = [item for item in objects if item.get("kind") == "book"]
    exact = [item for item in books if target_instruction(item) == text]
    if not exact:
        title = text[1:-1] if text.startswith("《") and text.endswith("》") else text
        exact = [
            item for item in books
            if item.get("title") == title or item.get("name") == text or str(item.get("book_id")) == text
        ]
    if len(exact) != 1:
        matches = [item["name"] for item in exact]
        raise ValueError(f"书名指令必须唯一对应一本书: {instruction!r}, matches={matches}")
    return exact[0]["name"]


def target_instruction(item):
    if item.get("kind") != "book":
        raise ValueError(f"训练指令目标不是书: {item.get('name')}")
    title = item.get("title")
    book_id = item.get("book_id")
    if not title or not book_id:
        raise ValueError(f"每本书必须具有书名和书目编号: {item.get('name')}")
    return (
        f"请从{item['bookshelf']}的{item['shelf']}取出《{title}》"
        f"（{item['name']}，书目编号{book_id}），"
        "保持夹爪抓取面与书面平行，然后将书递到用户面前。"
    )
