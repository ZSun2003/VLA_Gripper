"""Launch the private HPC simulator through SSH, using the user's existing host key."""

from pathlib import Path
import json
import os
from datetime import datetime
import shlex
import threading
import paramiko

HERE = Path(__file__).resolve().parent
_LOCAL_PATH = HERE.parent / "runs/private/hpc_path.txt"
DEFAULT_PATH = os.environ.get("VOICE_HPC_PATH") or (
    _LOCAL_PATH.read_text(encoding="utf-8").strip() if _LOCAL_PATH.is_file() else "/opt/VLA_Gripper"
)


class Remote:
    def __init__(self, speed=4.0, fps=12, gui=False, *, film=False, showcase=False):
        path = Path(os.environ.get("VOICE_SSH_FILE", HERE.parent / "SSH_password.md"))
        conn, secret = path.read_text().splitlines()[:2]
        args = shlex.split(conn)
        if len(args) != 4 or args[:2] != ["ssh", "-p"] or not args[2].isdecimal() or "@" not in args[3]:
            raise RuntimeError("请检查项目 SSH 配置格式")
        user, host = args[3].rsplit("@", 1)
        self.ssh = paramiko.SSHClient()
        self.ssh.load_system_host_keys()
        self.ssh.set_missing_host_key_policy(paramiko.RejectPolicy())
        self.ssh.connect(
            host,
            username=user,
            port=int(args[2]),
            password=secret.strip(),
            timeout=20,
            auth_timeout=20,
            banner_timeout=20,
            allow_agent=False,
            look_for_keys=False,
        )
        self.ssh.get_transport().set_keepalive(20)
        root = os.environ.get("VOICE_HPC_PATH", DEFAULT_PATH)
        demo_env = "env VOICE_SHOWCASE=1 " if showcase else ""
        command = (
            f"cd {shlex.quote(root)} && exec {demo_env}./VOICE/hpc.sh --speed {float(speed)} --fps {int(fps)}"
        )
        self.stdin, self.stdout, self.stderr = self.ssh.exec_command(
            command + (" --gui" if gui else "") + (" --film" if film else ""), get_pty=False
        )
        self.log = HERE / "reports" / f"remote-{datetime.now():%Y%m%d-%H%M%S}-{os.getpid()}.log"
        self.log.parent.mkdir(exist_ok=True)
        self.thread = threading.Thread(target=self._logs, daemon=True)
        self.thread.start()

    def _logs(self):
        with self.log.open("w") as out:
            for line in self.stderr:
                out.write(line)
                out.flush()

    def send(self, **fields):
        self.stdin.write(json.dumps(fields, ensure_ascii=False) + "\n")
        self.stdin.flush()

    def messages(self):
        for line in self.stdout:
            if line.startswith("{"):
                msg = json.loads(line)
                if msg.get("event") == "error":
                    raise RuntimeError(msg["message"])
                yield msg
        if self.stdout.channel.recv_exit_status() != 0:
            raise RuntimeError("HPC 启动或渲染失败，请查阅 VOICE/reports/remote-*.log")

    def close(self):
        try:
            self.send(quit=True)
            self.stdin.channel.shutdown_write()
            self.thread.join(12)
        except (OSError, EOFError, ValueError):
            pass
        finally:
            self.ssh.close()
