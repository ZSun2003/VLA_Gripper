"""Generate independently labelled training, development and held-out conversations."""
from collections import Counter
from pathlib import Path
import argparse
import json
import random

from IK_controller.book_sampling import BookSampling
from VLA.reader_slots import response, slot_prompt
from VLA.reader_inputs import (Shelf, ROOT, LEVELS, RACKS, COLOR_ALIASES, manifest_default,
                                      read, digest, verify_views)

def number(i):
    return "零一二三四五六七八九"[i] if i < 10 else "十" + (number(i-10) if i > 10 else "")


def samples(shelf, split, seed, *, slots=False):
    rng = random.Random(seed)
    train = split == "train"
    wraps, approvals, shifts, stops, waits = {
        "train": (["帮我拿一下{}", "拿取书架上的{}", "把{}拿下来", "请递给我{}", "取一下{}",
                   "能把{}拿给我吗", "帮忙找{}", "我要{}", "麻烦拿下{}", "{}"],
                  ["确认", "就这个", "嗯就是它", "就这本", "好", "可以拿了", "确认抓取", "拿吧", "对的", "对，就这本"],
                  ["往{}移", "{}移一本", "再向{}挪一本", "换成{}边那本", "往{}边移动一下", "往{}调整一本"],
                  ["取消", "这次算了", "取消任务", "停止", "别拿了", "重选"],
                  ["先别抓", "不确认", "不是这本", "还没确认", "等一下", "先等会儿", "先不要动"]),
        "dev": (["给我找找{}", "可以递给我{}吗", "替我拿来{}"],
                ["没错", "确定拿这本"], ["移到{}邻那本", "往{}挪一下"], ["终止"], ["不对", "先等等"]),
        "test": (["劳驾你帮我把{}取下来", "我想借阅{}", "请把{}递过来", "能帮我取下{}吗", "麻烦把{}拿到我面前"],
                 ["对，就是这本", "没错，拿吧", "确认无误", "就它了", "可以抓了"],
                 ["往{}边挪一格", "不是这本，向{}移一本", "改拿{}手边相邻的那本", "再往{}边一点"],
                 ["取消本次取书", "不用拿了"], ["暂时不要抓", "确认之前别动", "先不要拿", "这个不对"]),
    }[split]
    cases = {}
    def add(kind, text, b, op="approach", current=None, step=None, label=None):
        row_key = b["bookshelf"], b["shelf"]
        prompt, view = shelf.inputs(text, row_key, current)
        resp = {"op":op}
        if op in ("approach", "confirm_grasp", "adjust_target"):
            resp["target_id"]=b["name"]
        if op in ("approach", "adjust_target"):
            resp["requires_confirmation"]=True
        if step:
            resp["adjustment"]="adjust_left_1" if step<0 else "adjust_right_1"
        key=(prompt,view)
        line=dict(reader_weighted=True, sample_type=kind,instruction=text, image="shelf_views/"+view, current=current,
                  row=row_key, prompt=prompt, response=json.dumps(resp,ensure_ascii=False,separators=(",",":")))
        if slots:
            if kind in ("title", "unavailable"):
                label = response("title", b["title"])
            elif kind in ("confirmation", "early", "hold", "cancel"):
                label = response(dict(confirmation="yes", early="yes", hold="wait", cancel="cancel")[kind])
            elif kind.startswith("move_") or kind == "edge":
                label = response("left" if step < 0 else "right")
            assert label
            line.update(prompt=slot_prompt(text, bool(current)), response=label, reader_weighted=False)
        if key in cases:
            assert line["response"]==cases[key]["response"]
        cases[key]=line

    def request(key): return rng.choice(wraps).format(key)
    for key,row in shelf.rows.items():
        rack,level=key
        place=RACKS[rack.split("_")[-1]]+rng.choice(["书架","书柜"])
        level_text=LEVELS[level]
        if level_text!="中层":level_text=rng.choice([level_text,"最"+level_text])
        prefix=place+level_text
        place_code = RACKS[rack.split("_")[-1]] + LEVELS[level]
        for i,b in enumerate(row):
            name=b["name"]
            if name in shelf.paused:
                add("unavailable",request(b["title"]),b,"request_clarification")
                continue
            for fmt in (rng.sample(wraps,3) if train else [rng.choice(wraps)]):
                title = b["title"] if rng.random()<.72 else "《"+b["title"]+"》"
                add("title",fmt.format(title),b)
            for side,index in [("左",i+1),("右",len(row)-i)]:
                n=number(index) if rng.random()<.85 else str(index)
                positions=[f"从{side}数第{n}本",f"{side}起第{n}本",f"{side}边第{n}本"]
                if side=="右":positions.append(f"倒数第{n}本")
                if index==1:positions.append(f"最{side}边的那本")
                if split=="test":positions=[f"从{side}边数过去第{n}本",f"由{side}至{'左' if side=='右' else '右'}第{n}本"]
                for p in rng.sample(positions,2 if train else 1):
                    add("position",request(prefix+p+"书"),b, label=response("position",place_code+side+n))
                same=[z for z in row if z["color"]==b["color"]]
                if b==same[0 if side=="左" else -1]:
                    color=COLOR_ALIASES[b["color"]]
                    add("color",request(prefix+f"最{side}边的{color}的那本书"),b, label=response("color",place_code+side+color))
            if len(same)==1:
                add("color",request(prefix+"那本"+COLOR_ALIASES[b["color"]]+"的书"),b, label=response("color",place_code+"无"+COLOR_ALIASES[b["color"]]))
            else:
                add("ambiguous",request(prefix+COLOR_ALIASES[b["color"]]+"的书"),b,"request_clarification", label=response("color",place_code+"无"+COLOR_ALIASES[b["color"]]))
            for txt in rng.sample(approvals,2 if train else 1):
                add("confirmation",txt,b,"confirm_grasp",name)
            for step,direction in [(-1,"左"),(1,"右")]:
                j=i+step
                valid=0<=j<len(row) and row[j]["name"] not in shelf.paused
                new=row[j] if valid else b
                add("move_"+direction if valid else "edge",rng.choice(shifts).format(direction),new,
                    "adjust_target" if valid else "request_clarification",name,step if valid or slots else None)
            add("hold",rng.choice(waits),b,"request_clarification",name)
            add("cancel",rng.choice(stops),b,"reset",name)
            if i==0:add("early",rng.choice(approvals),b,"request_clarification")
    rows=list(cases.values())
    rng.shuffle(rows)
    if not train:
        limit=12 if split=="test" else 5
        counts=Counter()
        chosen=[]
        for r in rows:
            k=r["sample_type"]
            if counts[k]<limit:
                chosen.append(r)
                counts[k]+=1
        rows=chosen
    return [dict(r,sample_id=f"{split}_{i:04d}") for i,r in enumerate(rows)]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output",type=Path,default=ROOT/"reader_data")
    parser.add_argument("--slots", action="store_true")
    args=parser.parse_args()
    if args.manifest is None:
        args.manifest = manifest_default()
    if args.slots and args.output==ROOT/"reader_data":args.output=ROOT/"reader_slot_data"
    verify_views(args.manifest,ROOT/"shelf_views")
    manifest=read(args.manifest)
    shelf=Shelf(manifest,BookSampling(manifest).snapshot()["temporary_decorations"])
    args.output.mkdir(exist_ok=True,parents=True)
    used=set()
    summary=dict(scene=digest(args.manifest),paused=sorted(shelf.paused))
    for split,seed in [("train",5129),("dev",1901),("test",8723)]:
        rows=samples(shelf,split,seed,slots=args.slots)
        texts=set(r["instruction"] for r in rows)
        assert not used.intersection(texts)
        used.update(texts)
        file=args.output/(split+".jsonl")
        file.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows))
        summary[split]=dict(seed=seed,total=len(rows),counts=Counter(r["sample_type"] for r in rows),sha256=digest(file))
    (args.output/"split.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    print(summary)

if __name__=="__main__":main()
