"""Generate local test fixtures using a neural Mandarin voice, independent of ASR."""

import json
from .pronunciation import spoken
import sys
from .audio_io import HERE, save, RATE
import numpy as np
from scipy.signal import resample_poly

PHRASES = {
    "war": "帮我拿一下战争与和平",
    "white": "把白夜行拿下来",
    "blue": "帮我拿一下左侧书架最下层最右边的蓝色书",
    "right_top": "请帮我拿右侧书架最上层从右数第二本书",
    "right": "往右移",
    "left": "往左移",
    "yes": "确认",
    "this": "就这个",
    "stop": "取消",
    "no": "不确认",
    "wait": "请先不要抓",
    "wrong": "不是这本",
    "approve": "确认抓取",
    "move_r": "向右移一本",
    "move_l": "向左移一本",
    "paris": "把巴黎圣母院拿下来",
    "hold": "等一下",
    "shelf": "右侧书架",
    "blue_info": "帮我拿一下书柜最下层右边的那本蓝色的书",
    "south": "左侧书架",
    "farthest": "最右边的那一本",
    "einstein": "帮我拿一下爱因斯坦传",
    "decline": "还没确认",
    "dictionary": "拿取书架上的辞源",
    "cancel": "取消任务",
    "edge": "拿右侧书架最上层最右边的那本书",
    "other": "我想看一下窗外的天气",
    "negative": "不要拿这本书",
    "west": "请帮我拿正面书架最上层从左数第五本书",
    "war2": "把战争与和平拿下来",
    "affirm": "就是这本",
    "deny": "先别抓",
    "filler": "哎呀",
    "laugh": "哈哈哈",
    "meal": "今晚吃什么",
    "weather": "今天天气很好",
    "praise": "那本爱因斯坦传很不错啊",
    "casual": "那本爱因斯坦传很不错啊帮我拿下来看看",
    "bio": "帮我随便拿一本传记类作品下来",
    "mystery": "有没有适合推理迷的书",
    "another": "换一本吧",
    "chat_title": "我昨天看完了战争与和平",
    "mixed": "哎呀今天天气很好帮我拿一下白夜行",
    "detective": "有没有那种能猜出谁是凶手的书",
    "scifi": "我想看点星际旅行的科幻小说",
    "nobook": "帮我挑本关于园艺的书",
    "double": "帮我拿一下辞源和战争与和平",
    "unsafe": "他刚才说确认抓取",
    "decline2": "千万别确认",
    "look": "我想借本书看看",
    "random": "随便帮我拿一本书",
    "bio_title": "帮我拿一下爱因斯坦传",
    "tesla": "把特斯拉传拿下来",
    "beethoven": "拿一下贝多芬传",
    "heroes": "我想看水浒传",
    "chuan": "把白夜行传给我",
    "bank": "我今天要去银行",
    "row": "我说的是最上面那一行",
    "murder": "帮我拿一下无人生还",
    "return_book": "我今天去图书馆还书",
    "other_book": "还有没有别的推理小说",
    "math": "帮我找本数学书",
    "count": "从左数第三本",
    "volume": "帮我拿资本论第三卷",
    "roll": "把这张纸卷起来",
    "music": "我喜欢听音乐",
    "happy": "今天玩得很快乐",
    "again": "重新推荐一本传记",
    "mass": "这本书有多重",
    "chat_approval": "哈哈哈确认抓取",
}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--titles", action="store_true", help="仅生成新书名的普通话测试音频")
    args = parser.parse_args()
    phrases = PHRASES
    out = HERE / "samples"
    if args.titles:
        from .curriculum import TITLE_PRACTICE
        phrases = {f"{i:02}_{name}": text.rstrip("。") for i, (name, text) in enumerate(TITLE_PRACTICE, 1)}
        out = out / "titles"
    sys.path.insert(0, str(HERE / ".synth"))
    from piper import PiperVoice

    voice = PiperVoice.load(str(HERE / ".synth/zh_CN-huayan-medium.onnx"))
    out.mkdir(exist_ok=True, parents=True)
    previous = (
        json.loads((out / "expected.json").read_text()) if (out / "expected.json").is_file() else {}
    )
    readings = {key: spoken(text) for key, text in phrases.items()}
    if (out / "readings.json").is_file():
        previous = json.loads((out / "readings.json").read_text())
    for key, text in phrases.items():
        if previous.get(key) == readings[key] and (out / (key + ".wav")).is_file():
            continue
        audio = np.concatenate(
            [chunk.audio_float_array for chunk in voice.synthesize(readings[key] + "。")]
        )
        x = resample_poly(audio, RATE, voice.config.sample_rate)
        x = x * 0.82 / max(abs(x))
        save(out / (key + ".wav"), np.pad(x, (2400, 4800)))
    (out / "expected.json").write_text(json.dumps(phrases, indent=2, ensure_ascii=False))
    (out / "readings.json").write_text(json.dumps(readings, indent=2, ensure_ascii=False))
    print(len(phrases), "Mandarin clips")


if __name__ == "__main__":
    main()
