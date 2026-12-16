"""Run a local script on a remote machine (spark/x11): rsh.py HOST script.sh|script.py [args...]
Uploads to ~/rsh_<name> and executes with bash or the right python."""
import os, subprocess, sys, uuid

host = sys.argv[1]
path = sys.argv[2]
args = sys.argv[3:]
name = os.path.basename(path)
tag = f"rsh_{uuid.uuid4().hex[:8]}_{name}"
remote = f"~/tmp_rsh/{tag}"
data = open(path, "rb").read().replace(b"\r\n", b"\n")
if os.name == "nt":
    subprocess.run(["ssh", host, "mkdir -p ~/tmp_rsh"], check=False)
    subprocess.run(["scp", "-q", path, f"{host}:{remote}"], check=True)
else:
    subprocess.run(["ssh", host, "mkdir -p ~/tmp_rsh"], check=False)
    subprocess.run(["scp", "-q", path, f"{host}:{remote}"], check=True)

qargs = " ".join("'" + a.replace("'", "'\\''") + "'" for a in args)
if path.endswith(".py"):
    py = os.environ.get("RSH_PY", "~/LLM/venv/bin/python")
    cmd = f"{py} {remote} {qargs}"
else:
    cmd = f"bash {remote} {qargs}"
sys.exit(subprocess.run(["ssh", host, cmd]).returncode)
