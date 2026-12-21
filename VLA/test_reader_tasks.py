"""End-to-end scripted trials: real GPU generations and four independent Isaac worlds."""
from argparse import ArgumentParser, Namespace
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
import time
from VLA.reader import Session
from VLA.reader_inputs import ROOT, manifest_default, read
from VLA.reader_model import ReaderModel
from VLA.reader_slots import V6

CASES = {
    "title": (["帮我拿一下战争与和平", "就这个"], ["object_080"], "success"),
    "right": (["把那个书架最上层、倒数第二最左边的那本书帮我拿下来", "右边书架", "从右数第二本",
               "往右移", "确认"], ["object_071","object_072"], "success"),
    "left": (["帮我拿一下书柜最下层右边的那本蓝色的书", "左侧书架", "最右边的那一本",
              "往左移", "确认抓取"], ["object_083","object_082"], "success"),
    "stop": (["确认", "请把《辞源》拿下来", "不确认", "取消"], ["object_030"], "cancelled"),
}


class SerialInference(ReaderModel):
    mutex=Lock()
    def predict(self,*args,**kwargs):
        with self.mutex:
            return super().predict(*args,**kwargs)


class Probe(Session):
    def command(self,at_aim=None,image=None):
        if at_aim:
            status=image.parents[1]/"status.json"
            before=read(status)
            time.sleep(2.25)
            assert before==read(status) and before["status"]=="awaiting_confirmation"
            assert before["target_id"]==at_aim and before["completed_stages"][-1]=="move_to_aim"
            self.log("wait_probe",target_id=at_aim,frame=before["physics_frame"],duration=2.25)
        return super().command(at_aim,image)


def main():
    p=ArgumentParser()
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--cases",nargs="+",choices=CASES,default=list(CASES))
    p.add_argument("--adapter",type=Path,default=ROOT/V6)
    args=p.parse_args()
    manifest=manifest_default()
    model=SerialInference(manifest,args.adapter)
    def run(label):
        turns,expected,status=CASES[label]
        opts=Namespace(manifest=manifest,output=args.output/label,bookshelf=None,test_turns=turns,ik_only=False)
        session=Probe(opts,model)
        result=session.run()
        session.log("end",status=result)
        import json
        events=[json.loads(line) for line in session.events.read_text().splitlines()]
        stops=[r["target_id"] for r in events if r["event"]=="at_aim"]
        print("TASK",label,result,stops,flush=True)
        return stops==expected and status==result
    with ThreadPoolExecutor(max_workers=4) as pool:
        results=list(pool.map(run,args.cases))
    assert all(results),results

if __name__=="__main__":main()
