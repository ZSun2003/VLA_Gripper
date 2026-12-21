"""Keep the six-turn demo independent of a short-lived launching terminal."""

import fcntl
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
import webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "reports/.demo-desktop.log"
UNIT = "vla-books-demo.service"
FIREFOX = Path("/snap/firefox/current/usr/lib/firefox/firefox")


def running():
    return (
        subprocess.run(
            ["systemctl", "--user", "is-active", "--quiet", UNIT], check=False
        ).returncode
        == 0
    )


def launch():
    # No login item or on-disk unit. "结束演示" lets the service exit normally.
    if running():
        return
    LOG.parent.mkdir(exist_ok=True)
    with LOG.open("w"):
        LOG.chmod(0o600)
    subprocess.run(
        [
            "systemd-run",
            "--user",
            "--quiet",
            "--collect",
            "--service-type=exec",
            "--unit=" + UNIT,
            "--working-directory=" + str(HERE.parent),
            "--property=UMask=0077",
            "--property=StandardOutput=append:" + str(LOG),
            "--property=StandardError=inherit",
            str(HERE / "start.sh"),
            "demo",
            "--no-open",
        ],
        check=True,
    )


def endpoint():
    # Keep the per-session secret out of the service command line and the journal.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for _ in range(90):
        if not running():
            break
        match = re.search(
            r"^本地控制台 (http://127[.]0[.]0[.]1:[0-9]+/[A-Za-z0-9_-]{32}/)$",
            LOG.read_text(errors="replace"),
            re.MULTILINE,
        )
        if match:
            try:
                with opener.open(match[1] + "state", timeout=2) as res:
                    d = json.load(res)
                if len(d["prompts"]) == 6 and not d["record_only"]:
                    return match[1], d
            except (OSError, ValueError):
                pass
        time.sleep(0.25)
    raise SystemExit("本地演示没有响应，请检查 VOICE/reports/.demo-desktop.log。")


def show():
    url, _ = endpoint()
    if not FIREFOX.is_file():
        webbrowser.open(url)
        return
    with tempfile.TemporaryDirectory(prefix="vla-voice-demo-") as folder:
        Path(folder, "user.js").write_text(
            'user_pref("browser.shell.checkDefaultBrowser",false);\n'
            'user_pref("browser.aboutwelcome.enabled",false);\n'
            'user_pref("browser.startup.homepage_override.mstone","ignore");\n'
        )
        result = subprocess.run(
            [str(FIREFOX), "--no-remote", "-profile", folder, "--new-window", url],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        if result.returncode:
            raise SystemExit("Firefox 未能正常打开演示窗口。")


def main():
    os.umask(0o077)
    if sys.argv[1:] == ["--window"]:
        return show()
    if sys.argv[1:] == ["--status"]:
        _, d = endpoint()
        print(
            "本地服务正常",
            d["phase"],
            "HPC",
            d["hpc"],
            "中文识别",
            d["asr"],
            "麦克风",
            d["mic"],
            "可录音",
            d["can_speak"],
            "已完成",
            d["step"],
        )
        return
    LOG.parent.mkdir(exist_ok=True)
    with LOG.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        launch()
        endpoint()
    subprocess.run(
        [
            "systemd-run",
            "--user",
            "--quiet",
            "--collect",
            "--service-type=exec",
            "--working-directory=" + str(HERE.parent),
            "--property=UMask=0077",
            sys.executable,
            "-B",
            "-m",
            "VOICE.demo_window",
            "--window",
        ],
        check=True,
    )
    print("已请求打开语音取书窗口。点击「结束演示」可断开 HPC 并关闭本地服务。")


if __name__ == "__main__":
    main()
