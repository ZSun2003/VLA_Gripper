"""HPC-only Mandarin intent head on the resident OpenVLA language decoder."""

from pathlib import Path
import json
import numpy as np
from .topics import LABELS, TOPICS

HERE = Path(__file__).resolve().parent
FILE = HERE / "intent_v6.npz"


def features(model, lines):
    torch = model.torch
    tok = model.processor.tokenizer
    # Right pad locally, without mutating the tokenizer used for visual inference.
    ids = tok(lines, truncation=True, max_length=512, add_special_tokens=True)["input_ids"]
    n = max(map(len, ids))
    mask = torch.tensor([[1] * len(row) + [0] * (n - len(row)) for row in ids], device=model.device)
    ids = torch.tensor([row + [0] * (n - len(row)) for row in ids], device=model.device)
    decoder = model.model.get_base_model().language_model.model
    with torch.inference_mode():
        result = decoder(
            input_ids=ids,
            attention_mask=mask,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        cols = []
        count = mask.sum(1)
        mask[:, 0] = 0  # Ignore the constant BOS token.
        for i in (2, 9, 16, 23):
            hidden = torch.nn.functional.normalize(result.hidden_states[i].float(), dim=-1)
            avg = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            last = hidden[torch.arange(len(lines), device=model.device), count - 1]
            cols += [torch.nn.functional.normalize(avg), torch.nn.functional.normalize(last) * 0.26]
        return torch.cat(cols, dim=1).cpu().numpy()


def scaled(x, mu):
    y = x - mu
    return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-7)


class Intent:
    def __init__(self, model):
        self.model = model
        with np.load(FILE, allow_pickle=False) as data:
            if data["adapter"].item() != model.sha256 or data["labels"].tolist() != LABELS:
                raise RuntimeError("意图层与 OpenVLA 或书目分类版本不同，请重新训练")
            self.mean = data["mean"]
            self.weights = data["weights"]

    def classify(self, texts):
        scores = scaled(features(self.model, texts), self.mean) @ self.weights
        answers = []
        for row in scores:
            best, second = np.argsort(row)[-2:][::-1]
            answers.append(
                dict(
                    label=LABELS[best],
                    score=round(float(row[best]), 4),
                    margin=round(float(row[best] - row[second]), 4),
                )
            )
        return answers


def examples():
    train = {}
    for tag, (_, words) in TOPICS.items():
        for term in words.split():
            for template in (
                "来本{}的吧",
                "帮我随机选本{}的书下来",
                "你随便挑本{}给我吧",
                "给我拿本{}作品",
                "我爱看{}来一本",
                "我喜欢{}有合适的书吗",
                "有适合{}的推荐吗",
                "关于{}的作品有吗",
                "借我点{}方面的书看看",
                "帮我找{}迷会喜欢的书",
                "适合热爱{}的人的书",
                "帮我选个{}类型的",
                "有没有{}的故事可看",
                "选一本讲{}的书",
                "你们有没有{}类的书籍",
                "帮我找一些{}相关的书",
                "有讲{}的吗",
                "有什么{}类读物推荐吗",
                "我今天想看看{}",
                "从书架上选一本关于{}的作品递给我",
                "喜欢{}的人看什么好",
                "请问还有适合{}的书吗",
                "我比较喜欢{}能给我推荐一本吗",
                "给我挑本{}的拿下来",
                "哈哈给我找本{}吧",
                "能不能来点{}",
                "{}方面的书你帮我选",
                "想借本{}的",
            ):
                train[template.format(term)] = tag
        if tag == "随意选书":
            for term in words.split():
                train[term] = tag
    names = [b["title"] for b in json.loads((HERE / "sources.json").read_text()).values()]
    for book in names[::3]:
        for s in (
            "把{}拿过来",
            "有没有{}这本书",
            "劳烦帮忙借一下{}",
            "给我来本{}看看",
            "我觉得{}写得不错拿来看看吧",
            "我想看{}",
            "帮我拿一下{}",
            "那本{}挺有意思的能给我递过来吗",
            "嘿借我{}瞧瞧",
            "{}我想读一读",
            "我听说{}不错给我取来",
            "今晚吃啥呀对了把{}给我",
            "{}",
        ):
            train[s.format(book)] = "指定目标"
        for s in (
            "我上周读了{}",
            "我认为{}还挺好的",
            "上次我们谈到{}",
            "刚读了{}很精彩",
            "你听说过{}吗",
            "我很喜欢{}",
            "你看过{}没有",
            "我昨天说过要拿{}",
            "{}写得真好",
            "{}的作者是谁",
            "有人在讨论{}",
            "{}改编成电影了吗",
        ):
            train[s.format(book)] = "闲聊"
    for loc in ("左侧书架", "正面书架", "右边的书柜", "右侧书架", "对面书架", "那个书架", "书柜"):
        for desc in (
            "最上层从右数第二本",
            "下层最左边那本",
            "中间一层左边红色的书",
            "最下层靠右的蓝色书",
            "中间那层第四本",
            "上层最右边",
            "最底层",
        ):
            for s in ("递给我{}{}", "{}{}", "去拿{}{}吧"):
                train[s.format(loc, desc)] = "指定目标"
    for token in "午饭 早餐 晚餐 明天 气温 周末 电影 音乐 工作 考试 上课 开会 游泳 足球 咖啡 天气 房间 书店 运动 地铁 你好 上班 月亮 下雪 晴天 开心 散步 超市 外卖".split():
        for s in (
            "今天{}怎么样",
            "明天一起去{}吧",
            "我刚才在想{}的事",
            "聊聊{}吧",
            "我喜欢{}",
            "哈哈{}真不错",
            "你说{}好不好",
        ):
            train[s.format(token)] = "闲聊"
    for text in "吃过了吗 明天会下雨吗 麻烦帮我开灯 给我拿杯水 有没有人 哈哈哈哈 嗯嗯 啊 唉 哎哟 喂喂喂 上次吃的那家真好 谢谢你 你听得到吗 你在干什么 今天几号 来给我唱一首歌 我只是随口说说 打个电话 现在几点 请你帮我一下 往那边走 帮我订张票 开会了 谁也别动 帮我打开窗户 帮我找一下手机 热死我了 能不能帮我拿一下钥匙 你觉得推理小说好看吗 我不喜欢传记 我不想看书".split():
        train[text] = "闲聊"
    return train


# Wording held out from the fit. This is a diagnostic set, not end-user data.
CHECKS = {
    "闲聊": [
        "哎呀",
        "哈哈哈",
        "今晚吃什么",
        "今天天气很好",
        "帮我点份外卖吧",
        "明天一起去跑步吗",
        "听说爱因斯坦传写得不错",
        "上个月我看完了战争与和平",
        "你喜欢数学吗",
        "昨天电影真好看",
        "我刚才在和你聊天",
        "谁写的巴黎圣母院这本书",
        "我已经有这本书了",
        "把我的咖啡拿过来",
        "坐地铁还是打车",
    ],
    "指定目标": [
        "那本爱因斯坦传很不错啊帮我拿下来看看",
        "哎呀哈哈哈帮我拿一下战争与和平",
        "今天天气很好给我拿本白夜行吧",
        "我想借那本贝多芬传看看",
        "劳烦把正面书架最上层第一本给我",
        "来一本辞源",
        "有没有叫双城记的书",
    ],
    "人物传记": [
        "帮我随便拿一本传记类作品下来",
        "我想读读那些名人的一生",
        "有没有适合爱看人物生平的书",
        "想读点自传你能挑一本吗",
    ],
    "推理悬疑": [
        "有没有适合推理迷的书",
        "有喜欢动脑破案的人能看的书吗",
        "想看侦探破案的故事",
        "推荐个能让我猜谁是凶手的故事",
        "给我挑部悬疑小说",
    ],
    "科幻": ["我想找一本讲外星人的科幻书", "有什么星际旅行的故事吗"],
    "计算机": ["帮我选本和写代码相关的书", "找点计算机方面的书"],
    "历史": ["帮我拿本历史读物看看"],
    "物理": ["物理专业的学生适合看什么书"],
    "数学": ["来点数学相关的书吧"],
    "随意选书": ["随便帮我拿一本书"],
}


def fit():
    from VLA.reader_inputs import manifest_default
    from VLA.reader_model import ReaderModel

    model = ReaderModel(manifest_default())
    train = examples()
    cases = {s: label for label, texts in CHECKS.items() for s in texts}
    assert not set(cases).intersection(train)
    groups = sorted(train, key=len)
    batches = []
    for start in range(0, len(groups), 48):
        if start % 480 == 0:
            print(start, len(groups), flush=True)
        batches.append(features(model, groups[start : start + 48]))
    x = np.vstack(batches)
    y = np.eye(len(LABELS), dtype=np.float32)[[LABELS.index(train[t]) for t in groups]]
    mean = x.mean(axis=0)
    x = scaled(x, mean)
    gram = x @ x.T
    weights = x.T @ np.linalg.solve(gram + 0.15 * np.eye(len(groups), dtype=np.float32), y)
    np.savez_compressed(FILE, adapter=model.sha256, labels=LABELS, mean=mean, weights=weights)
    intent = Intent(model)
    rows = []
    for text, decision in zip(cases, intent.classify(list(cases)), strict=True):
        rows.append(dict(text=text, gold=cases[text], **decision))
        if cases[text] != decision["label"]:
            print("MISS", rows[-1], flush=True)
    result = dict(train=len(groups), correct=sum(c["label"] == c["gold"] for c in rows), total=len(rows))
    print("RESULT", result, flush=True)
    (HERE / "intent_tuned.json").write_text(
        json.dumps(dict(**result, rows=rows), ensure_ascii=False, indent=2)
    )


if __name__ == "__main__":
    fit()
