"""HPC text-to-robot controller. Run from the project root with -m VLA.reader."""
import argparse
import json
from pathlib import Path
import socket
import subprocess
import sys
import time
from datetime import datetime

from IK_controller.batch_collect import COLLECTOR, environment, policy_configuration, retry_with_diffusion, stop_process_group
from IK_controller.book_sampling import BookSampling
from IK_controller.reader_gate import Channel
from VLA.reader_inputs import ROOT, Shelf, read, describe, manifest_default, digest
from VLA.reader_language import Reader
from VLA.reader_model import ReaderModel
from VLA.reader_slots import V6


class Session:
    def __init__(self, args, model):
        self.args=args
        self.scripts=iter(args.test_turns) if args.test_turns else None
        self.pool=BookSampling(read(args.manifest))
        self.shelf=Shelf(read(args.manifest),self.pool.snapshot()["temporary_decorations"])
        self.reader=Reader(self.shelf, model, args.bookshelf)
        self.directory=args.output.resolve()
        self.directory.mkdir(parents=True,exist_ok=False)
        self.events=self.directory/"dialogue.jsonl"
        self.log("session", model_sha256=model.sha256, scene_sha256=digest(args.manifest),
                 scripted=self.scripts is not None, paused=sorted(self.shelf.paused))

    def log(self,event,**fields):
        with self.events.open("a",encoding="utf-8") as out:
            print(json.dumps(dict(event=event,wall_time=time.time(),**fields),ensure_ascii=False),file=out)

    def command(self,at_aim=None,image=None):
        while True:
            if self.scripts is not None:
                text=next(self.scripts,None)
                if text is not None:print("测试输入",text,flush=True)
            else:
                try:
                    # Only text typed after the arm stops is eligible to approve.
                    if at_aim:
                        import termios
                        termios.tcflush(sys.stdin.fileno(),termios.TCIFLUSH)
                    text=input("确认、微调或取消 > " if at_aim else "取书指令 > ")
                except EOFError:
                    text=None
            if text is None:
                self.log("end_of_input",target_id=at_aim)
                return "reset",None
            self.shelf.paused=set(self.pool.snapshot()["temporary_decorations"]) | {
                k for k,b in self.shelf.books.items() if not b.get("graspable",True)}
            result=self.reader.handle(text,at_aim,image)
            self.log("utterance",**result)
            op,target=result["op"],result["target_id"]
            if op=="request_clarification":
                print(result["reason"],flush=True)
                if len(result["candidates"])>1:
                    print("、".join(describe(self.shelf.books[n]) for n in result["candidates"][:8]),flush=True)
                continue
            return op,target

    def simulate(self,folder,name,separate,policy_stage):
        folder.mkdir()
        manifest=self.args.manifest.resolve()
        parent,child=socket.socketpair()
        channel=Channel(parent)
        command=[sys.executable,str(COLLECTOR),"--target",name,"--scene-manifest",str(manifest),
                 "--scene-urdf",str(manifest.with_name("vla_gripper_bookshelf_scene.urdf")),
                 "--output",str(folder),"--status-file",str(folder/"status.json"),"--seed","42",
                 "--kinematic","--omniscient","--no-images","--record-every","20",
                 "--ik-recovery","--prefer-direct-extension","--tolerance-profile","visual",
                 "--extraction-mode","free","--replan-execute","10","--align-planning-timeout","600",
                 "--dialogue-fd",str(child.fileno())]
        if separate:command.append("--separate-turn")
        if policy_stage:
            profile=policy_configuration("policy_v4_title")
            root=profile["root"]
            command+=["--policy-stage",policy_stage,"--policy-python",str(profile["python"]),
                      "--diffusion-checkpoint",str(root/"diffusion.pt"),"--residual-checkpoint",
                      str(root/"residual_tqc/residual_tqc.zip"),"--residual-normalization",
                      str(root/"residual_tqc/residual_tqc.vecnormalize.pkl"),
                      "--policy-inference-steps",str(profile["inference_steps"]),"--policy-replan-frames","4"]
        self.log("start",folder=folder.name,target_id=name,separate=separate,policy_stage=policy_stage)
        print("正在接近",describe(self.shelf.books[name]),"阶段记录",folder/"status.json",flush=True)
        with (folder/"collector.log").open("w") as logfile:
            proc=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=logfile,stderr=subprocess.STDOUT,
                                  cwd=ROOT.parent,env=environment(),pass_fds=(child.fileno(),),start_new_session=True)
        child.close()
        requested=None
        approved=None
        current=name
        try:
            while (message:=channel.receive()) is not None:
                if message.get("event")!="at_aim" or message.get("target_id")!=current:
                    raise RuntimeError("仿真返回的待确认目标不一致")
                requested=None
                self.reader.rejected=False
                self.log("at_aim",target_id=current,frame=message["physics_frame"],image=message["image"])
                print("已停在",describe(self.shelf.books[current]),"前方。现场相机图",message["image"],flush=True)
                op,selected=self.command(current,Path(message["image"]))
                if op=="approach" and selected==current:
                    # Repeating a title does not authorize a grasp.
                    while op=="approach" and selected==current:
                        print("已对准这本。请明确说“确认”或“就这个”才会抓取。",flush=True)
                        op,selected=self.command(current,Path(message["image"]))
                if op=="confirm_grasp":
                    if selected!=current:raise RuntimeError("确认与当前目标不符")
                    approved=current
                if op in ("adjust_target","approach"):
                    requested=selected
                if op=="approach":op="reselect"
                self.log("decision",target_id=current,op=op,next_id=requested)
                channel.send(dict(ticket=message["ticket"],target_id=current,op=op,next_id=requested))
                if op!="adjust_target":break
                current=requested
                print("正在移动到",describe(self.shelf.books[current]),flush=True)
            code=proc.wait()
        finally:
            channel.close()
            if proc.poll() is None:stop_process_group(proc)
        ep=folder/"episode_000000"
        if code!=0:raise RuntimeError(f"仿真进程退出码 {code}，请检查 {folder/'collector.log'}")
        if (ep/"stopped.json").exists():
            stopped=read(ep/"stopped.json")
            self.log("stopped",reason=stopped["reason"],next_id=requested)
            return {"reselect":requested,"status":"stopped"}
        result=read(ep/"episode.json")
        row=dict(success=result["success"],target_id=result["target_id"],
                 policy_profile="policy_v4_title" if policy_stage else "expert",
                 policy_stage=policy_stage, status="success" if result["success"] else "control_failure",
                 turn_planner=(result.get("presentation_planning") or {}).get("prepare_planner"),
                 failure_stage=(result.get("failure_diagnostics") or {}).get("stage"),
                 failure_reason=result.get("failure_reason"),approved=approved,
                 stages=result["completed_stages"], checks=result["success_checks"],
                 error_m=result["final_book_center_error_m"],calls=result["policy"]["calls"])
        if "insert" in row["stages"] or row["success"]:
            if not approved or approved!=row["target_id"] or approved!=result["confirmation"].get("approved_target"):
                raise RuntimeError("插入前的明确确认记录缺失")
        if row["success"] and not (len(row["stages"])==13 and len(row["checks"])==17 and all(row["checks"].values())):
            raise RuntimeError("未通过完整验收")
        self.log("result",**row)
        return row

    def run(self):
        op,name=self.command()
        if op=="reset":return "cancelled"
        if op!="approach":raise RuntimeError("未选择书本")
        separate=False
        policy_stage=None
        n=0
        while True:
            n+=1
            row=self.simulate(self.directory/f"attempt_{n:03d}",name,separate,policy_stage)
            if row["status"]=="stopped":
                if not row["reselect"]:return "cancelled"
                name=row["reselect"]
                separate=False
                policy_stage=None
                print("已停止旧目标，将从初始场景重新接近。",flush=True)
                continue
            name=row["target_id"]
            if row["success"]:
                print("递书完成",describe(self.shelf.books[name]),f"书心误差 {row['error_m']*1000:.2f} mm",flush=True)
                return "success"
            print("本次任务失败",row["failure_stage"],row["failure_reason"],flush=True)
            if name in self.pool.snapshot()["temporary_decorations"] or not retry_with_diffusion(row):return "failed"
            if not separate and row["turn_planner"]=="coupled_center_ik":
                separate=True
                print("先重试分段转身 IK。",flush=True)
            elif not self.args.ik_only:
                policy_stage=row["failure_stage"]
                print("使用滚动时域 Diffusion 重试失败阶段，到位后需重新确认。",flush=True)
            else:return "failed"


def main():
    parser=argparse.ArgumentParser(description="在 HPC 控制 Isaac Sim。文本输入，明确确认后才可插入。")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--views",type=Path,default=ROOT/"shelf_views")
    parser.add_argument("--adapter",type=Path,default=ROOT/V6)
    parser.add_argument("--bookshelf",choices=("bookshelf_west","bookshelf_south","bookshelf_north"),
                        help="为“那个书架”指定当前指向的书架。省略时会追问。")
    parser.add_argument("--output",type=Path,default=ROOT.parent/"runs"/datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    parser.add_argument("--test-turns",nargs="+",metavar="TEXT",help="仅用于仿真测试，到位后才读取下一条指定文本。")
    parser.add_argument("--ik-only",action="store_true")
    args=parser.parse_args()
    if args.manifest is None:
        args.manifest = manifest_default()
    if not args.test_turns and not sys.stdin.isatty():
        parser.error("交互模式需要终端，SSH 请使用 -t。仿真脚本请显式提供 --test-turns。")
    print("正在加载 OpenVLA 和书架相机图。对话记录",args.output,flush=True)
    model=ReaderModel(args.manifest,args.adapter,args.views)
    session=Session(args,model)
    status=session.run()
    session.log("end",status=status)
    print("SESSION_END",status,flush=True)
    return int(status=="failed")

if __name__=="__main__":
    raise SystemExit(main())
