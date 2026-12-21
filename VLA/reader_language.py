"""Validate the VLA proposal against spoken constraints, physical spines and the live gate."""
from dataclasses import dataclass
import re
import unicodedata

from VLA.reader_inputs import ROOT, VIEWS, read, describe
from VLA.reader_slots import slot_prompt, decide, bind_reference

VOCAB = read(ROOT/"vocabulary.json")


def norm(text):
    s=unicodedata.normalize("NFKC", text).lower()
    s=re.sub(r"[\s，。！、,.!?？：:；;·()《》“”‘’\-]", "", s)
    return title_aliases(s)


def title_aliases(s):
    """Normalize unambiguous spoken titles before matching the longest shelf label."""
    s = s.replace("契柯夫小说全集", "契诃夫小说全集")
    s = re.sub(r"(?:二[零〇][零〇]一|两千零一|二千零一)年?(?=太空漫游)", "2001", s)
    s = re.sub(r"(?:二[零〇]一[零〇]|[两二]千(?:零)?一?十)年?(?=太空漫游)", "2010", s)
    s = re.sub(r"(2001|2010)年(?=太空漫游)", r"\1", s)
    s = re.sub(r"(?:毛选|毛泽东选集)第?([一二三四五1-5])卷",
               lambda m: "毛泽东选集第" + m[1].translate(str.maketrans("12345", "一二三四五")) + "卷", s)
    if "三体" in s or "黑暗森林" in s or "死神永生" in s:
        for numeral, roman, subtitle in (("三3", "iii", "死神永生"), ("二2", "ii", "黑暗森林")):
            prefix = "三体" + roman
            # Consume the subtitle as a unit. A mismatched subtitle remains a
            # second reference and the multi-book guard asks for clarification.
            s = re.sub(rf"三体(?:第?[{numeral}](?:部|卷|册)?|{roman}(?!i))(?:{subtitle})?",
                       prefix + subtitle, s)
            s = s.replace("三体" + subtitle, prefix + subtitle)
            s = re.sub(rf"(?<!{prefix}){subtitle}", prefix + subtitle, s)
        s = re.sub(r"三体(?:第?[一1](?:部|卷|册)|[一1](?=$|拿|给|吧)|i(?!i))", "三体", s)
    return s


def variants(key):
    return {norm(s) for values in VOCAB[key].values() for s in values}


APPROVE = (variants("confirm") | {"确定", "确定拿这本", "就是这本", "就这本", "就它了", "可以抓了", "可以拿了", "确认无误",
             "对就是这本", "没错拿吧", "对就这本", "嗯就是它", "就拿这个", "确认拿这本", "拿这本吧", "是这本", "对就是这个"})
APPROVE.update(lead + choice for lead in ("对", "对的", "是的", "没错", "好", "好的", "嗯")
               for choice in ("就它", "就是它", "就它了", "就这个", "就是这个", "就这本", "就是这本"))
CANCEL = variants("reset") | {"取消", "重选", "这次算了", "取消任务", "停止", "别拿了", "取消本次取书", "不用拿了", "终止", "算了"}
MOVE = {}
for direction,step,side in (("左",-1,"left"),("右",1,"right")):
    for s in variants("adjust_"+side):
        MOVE[s]=step
RACK_PATTERNS = {
    "bookshelf_west": r"(?:正对面|正前方|正面|前面|对面|西侧|西边|西面|中间)(?:的|那个|的那个)?(?:书柜|书架|架子|柜子)",
    "bookshelf_north": r"(?:右(?:手)?(?:边|侧|方)?|北侧|北边|北面)(?:的|那个|的那个)?(?:书柜|书架|架子|柜子)",
    "bookshelf_south": r"(?:左(?:手)?(?:边|侧|方)?|南侧|南边|南面)(?:的|那个|的那个)?(?:书柜|书架|架子|柜子)",
}
SHORT_RACK = {"左边":"bookshelf_south","左侧":"bookshelf_south","南侧":"bookshelf_south",
              "右边":"bookshelf_north","右侧":"bookshelf_north","北侧":"bookshelf_north",
              "正面":"bookshelf_west","对面":"bookshelf_west","西侧":"bookshelf_west"}
LEVEL_PATTERNS = {
    "space_350_upper": r"最?(?:上|顶|高)(?:面|边|方|部)?(?:的)?(?:那一?|一)?层|第?[三3]层|最上面|顶排",
    "space_350_lower": r"最?(?:下|底|低)(?:面|边|方|部)?(?:的)?(?:那一?|一)?层|第?[一1]层|最下面|底排",
    "space_350_middle": r"中(?:间)?(?:的)?(?:那一?|一)?层|第?[二2]层|中间那排",
}
DIGITS="零一二三四五六七八九"
NUM="[零一二三四五六七八九十两0-9]+"


def integer(x):
    x=x.replace("两","二")
    if x.isdecimal():return int(x) if len(x)<=3 else -1
    if len(x)==1 and x in DIGITS:return DIGITS.index(x)
    m=re.fullmatch("([一二三四五六七八九]?)十([一二三四五六七八九]?)",x)
    return (DIGITS.index(m[1]) if m[1] else 1)*10+DIGITS.index(m[2] or "零") if m else -1


def direction(text):
    if text in MOVE:return MOVE[text]
    m=re.fullmatch(r"(?:不对|错了|不是这本|不是这个|不|请)?(?:再|请|改|换成|改拿|移到|换到|换|稍微)*(?:往|向)?(左|右)(?:手)?(?:边|侧|邻)?(?:相邻的|的)?(?:移|挪|挪动|移动|平移|调整|偏|换|走)?(?:那本|的那本|一本|一格|一下|一点点?|1本|一位|一个位置)?(?:书|吧)?",text)
    if m and text not in ("左","右","左边","右边","左侧","右侧"):
        return -1 if m[1]=="左" else 1


def extract_aliases(s, key, patterns):
    matched=set()
    aliases=[(norm(a),k) for k,v in VOCAB[key].items() for terms in v.values() for a in terms]
    for token,k in sorted(aliases,key=lambda x:-len(x[0])):
        if token in s:
            matched.add(k)
            s=s.replace(token,"")
    for k,pattern in patterns.items():
        if re.search(pattern,s):
            matched.add(k)
            s=re.sub(pattern,"",s)
    return s,matched


@dataclass
class Query:
    rack: str = ""
    level: str = ""
    color: str = ""
    side: str = ""
    count: int = 0
    extreme: bool = False
    title: str = ""
    conflict: bool = False


def extract(text, shelf, prior=None):
    s=norm(text)
    q=Query()
    bracket=re.findall(r"《([^》]+)》",text)
    titles=[]
    if bracket:
        titles=list(map(norm,bracket))
        for x in titles:s=s.replace(x,"")
        if any(norm(title) in s for title in shelf.titles):
            return q,"一次只能取一本，请说一个书名。"
    else:
        # Prefer the longest title. Do not resolve two titles to the first match.
        for title in shelf.titles:
            token=norm(title)
            if token and token in s:
                # A short name such as 少年 can occur inside a longer, absent title.
                if len(token) <= 2 and not re.search(re.escape(token)+r"(?:$|这本|那本|[那这]部|拿|取|给|递|带|借|吗|吧|啊|呀|可以|放)",s):
                    continue
                titles.append(token)
                s=s.replace(token,"")
    if len(titles)>1:return q,"一次只能取一本，请说一个书名。"
    if titles:
        if not titles[0]:return q,"请补充书名。"
        q.title=titles[0]
    if not titles and prior and not prior.rack and s in SHORT_RACK:
        q.rack=SHORT_RACK[s]
        s=""
    s,racks=extract_aliases(s,"bookshelf",RACK_PATTERNS)
    # Match complete level phrases before aliases like “一层” inside “上面一层”.
    long_levels=set()
    for k,pattern in LEVEL_PATTERNS.items():
        if re.search(pattern,s):
            long_levels.add(k)
            s=re.sub(pattern,"",s)
    s,levels=extract_aliases(s,"shelf",{})
    levels|=long_levels
    s,colors=extract_aliases(s,"color",{})
    if max(map(len,(racks,levels,colors)))>1:return q,"描述中有多个书架、层或颜色，请只指定一项。"
    q.rack=next(iter(racks),q.rack)
    q.level=next(iter(levels),"")
    q.color=next(iter(colors),"")
    sides=re.findall("[左右]",s)
    paired=re.search(r"(?:从|由)?(左|右)(?:边|侧)?(?:往|向|到|至)(左|右)",s)
    if paired and paired[1]!=paired[2]:
        sides=[paired[1]]
    if ("倒数" in s and "左" in sides and not paired) or len(set(sides))>1:
        q.conflict=True
    q.side=sides[0] if sides and not q.conflict else ""
    if "倒数" in s and not q.side and not q.conflict:q.side="右"
    nums=re.findall(r"(?:倒数第?|第|[左右]起|[左右]数)("+NUM+r")",s)
    if len(nums)>1:q.conflict=True
    if nums:
        q.count=integer(nums[-1])
        if q.count<=0:return q,"序号需要是正整数。"
    q.extreme=bool(re.search("最靠?[左右]|[左右]端",s))
    if not any((q.rack,q.level,q.color,q.side,q.count,q.title,q.conflict)):
        return q,"请提供书名，或者书架、层和位置。"
    if prior and not q.title:
        for field in ("rack","level","color"):
            if not getattr(q,field):setattr(q,field,getattr(prior,field))
        if not q.side and not q.count:
            q.side,q.extreme,q.count,q.conflict=prior.side,prior.extreme,prior.count,prior.conflict
        elif not q.count and (prior.conflict or (prior.count and not prior.side)):
            q.count=prior.count
        elif q.count and not q.side and not prior.conflict:
            q.side=prior.side
    return q,None


class Reader:
    def __init__(self, shelf, model, rack=None):
        self.shelf=shelf
        self.model=model
        self.rack=rack
        self.pending=None
        self.rejected=False

    def locate(self,q):
        shelf=self.shelf
        if not q.rack and not q.title:q.rack=self.rack or ""
        if not q.title and not q.rack:
            return [],"指的是哪座书架？请说左侧、正面或右侧书架。"
        if not q.title and not q.level:
            return [],"请说明上层、中层或下层。"
        if q.conflict or (q.count and not q.side):
            return [],"请说明从左数还是从右数第几本。"
        found=[]
        for (rack,level),row in shelf.rows.items():
            if q.rack and q.rack!=rack or q.level and q.level!=level:continue
            if q.side=="右":row=row[::-1]
            if q.count:
                row=row[q.count-1:q.count]
            elif q.side and not q.extreme and q.color:
                row=row[:(len(row)+1)//2]
            if q.title:row=[b for b in row if norm(b.get("title") or "")==q.title]
            if q.color:row=[b for b in row if b["color"]==q.color]
            if q.side and not q.count and (q.extreme or not q.color):row=row[:1]
            found.extend(row)
        if not found:return [],"没有符合描述的书，请核对书名或位置。"
        if len(found)>1:return found,"有多本符合条件，请补充书名或从哪边数第几本。"
        if found[0]["name"] in shelf.paused:
            return found,describe(found[0])+"已暂停取书，请换一本。"
        return found,None

    def handle(self,text,at_aim=None,live=None):
        s=norm(text)
        shelf=self.shelf
        current=shelf.books.get(at_aim)
        q=None
        reason=None
        target=None
        shift=direction(s)
        op="request_clarification"
        found=[]
        waiting_only=False
        if len(text)>160 or not s:
            reason="请用一句简短的取书指令。"
            waiting_only=True
        elif s in CANCEL:
            op="reset"
            self.pending=None
            self.rejected=False
        elif s in APPROVE:
            if re.search("[?？]",text):
                waiting_only=True
                reason="仍在等待。请单独说“确认”或“就这个”。"
            elif current and not self.rejected and at_aim not in shelf.paused:
                op,target="confirm_grasp",at_aim
            else:reason="没有已到位且可确认的目标，请先指定书本。"
        elif shift:
            if not current:reason="请先指定目标，等机械臂到位后再微调。"
            else:
                neighbor=shelf.neighbor(at_aim,shift)
                if not neighbor:reason="已到这一排的边界，不能继续向该方向移动。"
                elif neighbor in shelf.paused:reason="相邻的一本已暂停取书，不会跳过它。"
                else:op,target="adjust_target",neighbor
        elif re.search("不是|不对|并非|错误|错了|选错|换一本|换一个|不想要|不要这",s):
            reason="已否定当前目标。请重新选择、左右微调或取消。"
        elif re.search("别|不要|不确认|暂时|没确认|等一|等等|等会|先停|取消|不拿|不取|再说|之前|不抓|不行|暂停|稍等|先缓|不批准|没说|等我",s):
            reason="已保持暂停。需要继续时请确认、改选或取消。"
            waiting_only=True
        else:
            q,reason=extract(text,shelf,self.pending)
            if not reason:
                found,reason=self.locate(q)
                self.pending=q if reason and not q.title else None
                if not reason:
                    target=found[0]["name"]
                    op="approach"
        if op in ("approach","adjust_target","reset"):
            self.pending=None
            self.rejected=False
        if reason and current and not waiting_only:
            self.rejected=True
        # Missing rack/level can never trigger motion, even if the model guesses an ID.
        anchor=(current if shift or s in APPROVE else None) or (found[0] if found else current)
        if anchor:key=(anchor["bookshelf"],anchor["shelf"])
        elif q and (q.rack,q.level) in shelf.rows:key=(q.rack,q.level)
        else:key=next(iter(shelf.rows))
        slots=getattr(self.model,"action_format","id")=="slots"
        if slots:
            prompt,view=slot_prompt(text[:160],bool(current)),VIEWS[key[0]]+"_rgb.png"
        else:
            prompt,view=shelf.inputs(text[:160],key,at_aim)
        output=self.model.predict(prompt,view,live if current and key[0]==current["bookshelf"] else None)
        generated=decide(output["prediction"],self,at_aim) if slots else output["prediction"]
        pred=bind_reference(output["prediction"],self,text,generated) if slots else generated
        match=(pred.get("op")==op and pred.get("target_id")==target
               and (op not in ("approach","adjust_target") or pred.get("requires_confirmation") is True)
               and (op!="adjust_target" or pred.get("adjustment")==("adjust_left_1" if shift<0 else "adjust_right_1")))
        grounding="scene_guard"
        if match:
            op,target=pred["op"],pred.get("target_id")
            grounding="vla_with_reference" if pred!=generated else "vla_validated"
        return dict(text=text,op=op,target_id=target,at_aim=at_aim,
                    grounding=grounding,reason=reason,candidates=[b["name"] for b in found],
                    model=output,proposal=generated,bound_proposal=pred)
