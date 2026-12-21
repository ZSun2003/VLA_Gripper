"""Review a guided recording set offline. Never opens the microphone or contacts the robot."""

from pathlib import Path
from argparse import ArgumentParser
from .curriculum import PROMPTS, SECTIONS, as_spoken
from .personal import Personal, archive
from .dialogue import APPROVALS
from .audio_io import HERE, stats, distorted
from .speech import Mandarin, decode, waveform
from VLA.reader_language import norm


def evaluate(folder, personal=False):
    root = folder.parent if (folder / "manifest.jsonl").exists() else folder
    files, entries = archive(root)
    model = Personal(root)
    recognizer = Mandarin() if personal else None
    current = {
        item["index"]: item for item in entries if root == folder or files[item["file"]].parent == folder
    }
    report = []
    for i, phrase in enumerate(PROMPTS):
        item = current.get(i)
        if item is None:
            report.append({"number": i + 1, "prompt": phrase, "result": "未录"})
            continue
        wav = files[item["file"]]
        x = waveform(wav)
        levels = stats(x)
        expected = norm(as_spoken(model.labels.get(item["file"], item["prompt"])))
        error = None
        if recognizer is not None:
            from .measure import segment

            try:
                sample = segment(x, model.profile.get("tail", 0.8), True)
                if sample is None:
                    raise RuntimeError("未检测到声音")
                item = {**item, **model.apply(sample, decode(recognizer, sample), recognizer)}
            except RuntimeError as e:
                error = str(e)
        match = norm(as_spoken(item["command"])) == expected
        expected_yes = expected in APPROVALS
        if error:
            state = error
        elif SECTIONS[i] == "自由表达" and item["file"] not in model.labels:
            state = "请填写实际说法"
        elif item["affirmed"] and not expected_yes:
            state = "误判为批准，需复核"
        elif distorted(x):
            state = "出现削波，建议重录"
        elif expected_yes and not item["affirmed"]:
            state = "确认未通过双重识别"
        elif not match:
            state = "请核对转写"
        else:
            state = "通过"
        report.append(
            dict(
                number=i + 1,
                prompt=item["prompt"],
                result=state,
                heard=item["text"],
                command=item["command"],
                seconds=round(len(x) / 16000, 2),
                peak_dbfs=levels["peak_dbfs"],
                clipped=levels["clipped"],
            )
        )
    return report


def main():
    parser = ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path)
    parser.add_argument("--personal", action="store_true", help="按当前个人配置重新分句和识别")
    args = parser.parse_args()
    sets = sorted((HERE / "recordings").glob("*/manifest.jsonl"))
    if not sets and args.folder is None:
        print("暂无录音。请先运行 ./VOICE/start.sh record。")
        return
    folder = args.folder or (HERE / "recordings")
    rows = evaluate(folder, args.personal)
    for r in rows:
        if r["result"] == "未录":
            continue
        print(f"{r['number']:2}  {r['result']}   {r.get('command', '')}")
    print(f"逐句核对通过 {sum(r['result'] == '通过' for r in rows)}/{len(rows)}，采用每句最后一次录音。")
    print("本次目录", folder)


if __name__ == "__main__":
    main()
