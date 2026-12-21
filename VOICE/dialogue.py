"""Ground OpenVLA's Mandarin intent predictions using the actual available shelf."""

import json
import os
import random
import re
import time
from .tracks import HERE, verified_index
from .topics import TOPICS, SUBSETS
from VLA.reader_language import APPROVE, CANCEL, direction, norm, extract, Reader

APPROVALS = {
    "确认",
    "就这个",
    "确认抓取",
    "没错拿吧",
    "就是它",
    "对就是它",
    "对就是这本",
    "就是这本",
    "就这本",
    "就它了",
    "可以抓了",
    "可以拿了",
    "我确认",
    "确认拿这本",
    "就拿这个",
    "没错就是它",
    "对就这本",
}
RETIRED = tuple(norm(c["old"]) for c in json.loads((HERE / "title_changes.json").read_text()).values())
AGAIN = {
    "换一本",
    "换一本吧",
    "换一个",
    "再来一本",
    "换本别的",
    "还有别的吗",
    "还有其他的吗",
    "换一本看看",
    "换本同类的",
    "再推荐一本",
}
PAUSE = re.compile(
    "不确认|别确认|不要|还没|没确认|不批准|不对|不是|并非|先别|别动|暂时|别拿|别取|不拿|不想|不取|不需要|别抓|不抓|不行|稍等|等一下|等会|等等|先停|暂停|等我|取消|不喜欢|先放着|先不|不许|没说|没让|(?<!能)不能|还不|不准|别给|别帮|用不着|别再|不要动|选错|错了|停一下|停下来|停下吧|别选"
)
FILLER = re.compile(r"^(?:(?:嗯+|哎呀|哎哟|哈{2,}|嘿+|呃+|额+|唉+|那个啊|麻烦你了|对了|你好呀|嗨)+)")
REQUEST = re.compile(
    r"拿|取|借|递|挑|选|找|给我|帮我|带过来|给咱|来本|来一本|来部|来点|想看|想读|想要|想借|让我看|我想翻|我想瞧|我想了解|能看看|想翻|要看|要读|就要|我要|给本|有没有|有啥|有什么|有.*吗$|适合.*看|推荐|看看吧|买本|来个|读点|看点|想找"
)
TALK = re.compile(
    r"谁写|作者是谁|读过吗|看过吗|写得怎么样|好看吗|评价一下|讲的是什么|讲了什么|刚才.{0,4}说|复述|他说|她说|你说过|提到|举个例子|命令是|假如|如果|假设|上次拿|拿过(?!来|去|给)|已经拿|昨天拿|我读完|看完了|介绍一下|解释一下|什么意思|我说的是|听说过吗"
)
POSITION = re.compile(
    r"书架|书柜|[上下中底顶一二三]层|从[左右]数|倒数|第[一二三四五六七八九十0-9]+本|最[左右]|[红黄蓝青绿黑白紫橙粉灰]色.{0,4}书"
)
# Explicit narrower subjects supplement the learned semantic representation.
TERMS = {topic: tuple(words.split()) for topic, (_, words) in TOPICS.items() if topic != "随意选书"}
TERMS["人物传记"] += ("名人的一生", "一生的故事", "人物生平", "名人经历", "个人传记")
TERMS["推理悬疑"] += (
    "凶手",
    "悬案",
    "查凶",
    "探长",
    "线索解谜",
    "推凶",
    "东野圭吾",
    "柯南道尔",
    "克里斯蒂",
)
TERMS["科幻"] += ("外星人", "银河帝国", "星际旅行")
TERMS["鲁迅作品"] += ("鲁迅", "周树人")
RANDOM = re.compile(
    r"^(?:请|你|我|帮|给|来|让|替|随便|任意|都行|挑|选|找|取|拿|一|本|部|什么|都可以|哪|随意|随机|推荐|书|看看|看|读|下|吧|啊|点|个|的|作品|就好|都好|都成|就行|借|你来定|没有偏好)+$"
)


def category(text, pred):
    # Require independent evidence before a specific genre can turn into a pick.
    tags = {topic for topic, terms in TERMS.items() if any(t in text for t in terms)}
    if "人物传记" in tags and "物理" in tags and "物理学家" in text:
        tags.remove("物理")
    if "鲁迅作品" in tags:
        tags.discard("文学名著")
    if len(tags) > 1:
        return None, "有多个主题，请先选一个，或直接说一个书名。"
    if tags:
        topic = tags.pop()
        if pred["label"] == "闲聊" and pred["score"] > 0.56 and pred["margin"] > 0.36:
            return None, "你是想取一本" + topic + "类的书吗？请把请求单独说一遍。"
        return topic, "模型与书目一致" if pred["label"] == topic else "主题词与书目核验"
    if RANDOM.fullmatch(text) and re.search("随便|随机|随意|任意|都行|你来定|都可以", text):
        return "随意选书", "随机选书"
    if pred["label"] in TERMS and pred["margin"] > 0.28 and pred["score"] > 0.53:
        return None, "想找" + pred["label"] + "类的书吗？请说出主题或书名。"
    return None, "没有确定可取的主题。请补充书名、位置或类型。"


class Dialogue:
    def __init__(self, shelf, model, intent, rng=None):
        self.shelf = shelf
        self.model = model
        self.reader = Reader(shelf, model)
        self.showcase = os.environ.get("VOICE_SHOWCASE") == "1"
        self.approvals = APPROVALS
        if self.showcase:
            from .demo_rules import EXTRA_APPROVALS
            self.approvals = APPROVALS | EXTRA_APPROVALS
        self.intent = intent
        self.rng = rng or random.SystemRandom()
        self.bank = set(verified_index()["tracks"])
        self.shelf.paused.update(self.shelf.books.keys() - self.bank)
        self.topic = None
        self.choices = []
        self.used = set()

    def handle(self, turn):
        text = turn["text"]
        s = norm(text)
        current = turn.get("current")
        photo = turn.get("photo") if current else None
        start = time.monotonic()
        meta = dict(original=text, command=None, category=None)

        def bypass(reason, ignore=False):
            if current and not ignore and not PAUSE.search(s) and "单独说" not in reason:
                self.reader.rejected = True
            return dict(
                op="ignore" if ignore else "request_clarification",
                target_id=None,
                grounding="ignored" if ignore else "intent_guard",
                reason=reason,
                candidates=[],
                model=dict(
                    adapter=self.model.adapter.name,
                    raw="",
                    live=False,
                    seconds=round(time.monotonic() - start, 3),
                ),
                intent=meta,
            )

        def call(command, expected=None):
            meta["command"] = command
            result = self.reader.handle(command, current, photo)
            result["intent"] = meta
            if result["op"] == "confirm_grasp" and (
                not current
                or s not in self.approvals
                or not turn.get("affirmed")
                or result["target_id"] != current
                or command != text
            ):
                return bypass("请到位后单独说“确认抓取”或“就这个”。")
            if expected and (result["op"] != "approach" or result["target_id"] != expected):
                return bypass("目标与书目不一致，请说明书名。")
            if result["op"] in ("approach", "adjust_target") and (
                result["target_id"] not in self.bank or result["target_id"] in self.shelf.paused
            ):
                return bypass("这本书暂时没有已通过测试的路径，请换一本。")
            if result["op"] in ("approach", "adjust_target") and not expected:
                self.topic = None
            return result

        def choose():
            names = [
                n for n in self.choices if n != current and n not in self.shelf.paused and n in self.bank
            ]
            if not names:
                return bypass("当前没有其他符合条件且能取的书，请换个主题。")
            available = [n for n in names if n not in self.used]
            if not available:
                self.used.clear()
                available = names
            chosen = self.rng.choice(available)
            self.used.add(chosen)
            meta.update(category=self.topic, candidate_count=len(names), target=chosen)
            return call("帮我拿一下《" + self.shelf.books[chosen]["title"] + "》", chosen)

        # Controls are accepted only as complete utterances. No language rewrite can grant consent.
        if s in CANCEL or s in APPROVE or direction(s):
            return call(text)
        if s in AGAIN:
            if self.topic and current:
                return choose()
            self.reader.rejected = bool(current)
            return bypass("请再说一个书名或想看的类型。")
        if PAUSE.search(s):
            if re.search("不是|不要这|别拿这|不对|选错|不想要", s):
                self.reader.rejected = bool(current)
            return bypass("保持暂停，请重新选择、明确确认或取消。")
        if re.search("确认|批准|就这个|就是这本|抓取|可以拿了", s):
            return bypass("请把取书、微调和确认分开说。", True)
        clean = FILLER.sub("", s)
        if not clean:
            return bypass("已忽略语气词", True)
        if direction(clean):
            return call(clean)
        if clean in CANCEL:
            return call(clean)
        if any(title in clean for title in RETIRED):
            return bypass("这本书已从当前书目移除，请选另一本。")
        focus = (
            re.sub("随便|随机|随意|任意", "", clean)
            if re.search("类|作品|传记|小说|主题|科幻|推理", clean)
            else clean
        )
        pred = self.intent.classify([focus])[0]
        meta.update(pred)
        if TALK.search(clean):
            return bypass("已忽略非取书对话", True)
        if len(clean) > 100:
            return bypass("请简短说明要取的书。")
        request = bool(REQUEST.search(clean))
        where = bool(POSITION.search(clean))
        # Preserve multiple titles even when recognition corrupts their conjunction.
        rest = clean
        mentions = []
        for title in self.shelf.titles:
            token = norm(title)
            if token and token in rest:
                mentions.append(title)
                rest = rest.replace(token, "")
        if len(mentions) > 1 and request:
            return bypass("一次只能取一本，请指定其中的一本。")
        q, err = extract(clean, self.shelf)
        if self.showcase and not current and not err:
            from .demo_rules import position
            spine = position(text, q, self.shelf)
            if spine:
                meta["color_rule"] = "左半排三本青色书的中间一本"
                return call(f"请帮我拿正面书架最上层从左数第{spine['row_index']}本书", spine["name"])
        if err and "一次只能" in err:
            return bypass(err)
        if q.title:
            if self.showcase and current and clean == "算了还是看看" + q.title + "吧":
                # A replacement request at a confirmed stop, never consent to grasp.
                request = True
            if (
                pred["label"] == "指定目标"
                and pred["margin"] > 0.21
                and re.search("想|能不能|劳烦|麻烦|递来|给我|来一|看看|要一本|翻翻", clean)
            ):
                request = True
            if (
                not request
                and clean != q.title
                and not re.fullmatch(
                    "(?:那本|这本|一本)?" + re.escape(q.title) + "(?:这本书|那本书|吧|谢谢)?", clean
                )
            ):
                return bypass("已忽略对书的评价", True)
            if where or q.rack or q.color or q.level or q.count:
                return call(clean)
            title = next(
                (b["title"] for b in self.shelf.books.values() if norm(b.get("title") or "") == q.title),
                None,
            )
            if title:
                return call("帮我拿一下《" + title + "》")
        if self.reader.pending and (q.rack or q.side or q.color or q.level or q.count or where):
            return call(clean)
        if where and (
            request
            or not re.search(
                "天气|真漂亮|好看|脏了|真好|真高|好像|已经|看过|有点|很高|很多|好大|聊天", clean
            )
        ):
            if any(term in clean for terms in TERMS.values() for term in terms) and not q.title:
                return bypass("请指定书名，或单独说希望推荐的类型。")
            return call(clean)
        if not request:
            if (
                pred["label"] in TERMS
                and pred["margin"] > 0.20
                and re.search("来|想|可以|能否|有没有|劳烦|感兴趣", clean)
            ):
                return bypass("你想要" + pred["label"] + "类的书吗？请说出主题或书名。")
            return bypass("已忽略闲聊", True)
        if not re.search(
            "本|书|作品|读|看|借|推荐|小说|故事|拿|文集|挑|传记|探案|破案|推理|科幻", clean
        ):
            return bypass("已忽略非取书请求", True)
        tag, why = category(clean, pred)
        if not tag:
            if not re.search("书|本|作品|借|读|传记|小说", clean):
                return bypass("已忽略闲聊", True)
            return bypass(why)
        self.topic = tag
        self.used.clear()
        ids = TOPICS[tag][0].split()
        candidates = {f"object_{n}" for n in ids} if ids else self.bank
        for pattern, (topic, subset) in SUBSETS.items():
            if topic == tag and re.search(pattern, clean):
                candidates = candidates.intersection("object_" + n for n in subset.split())
        self.choices = sorted(candidates.intersection(self.shelf.books))
        meta["basis"] = why
        return choose()
