"""Tiny helper: run a bash script from a local file on x11 via SSH.

Usage: python scripts/_ssh_run.py <path-to-bash-script>
"""
import subprocess
import sys
from pathlib import Path

script = Path(sys.argv[1]).read_text(encoding="utf-8")
r = subprocess.run(
    ["ssh", "-o", "ConnectTimeout=15", "x11", "bash -s"],
    input=script.encode("utf-8"),
    capture_output=True,
)
sys.stdout.write(r.stdout.decode("utf-8", "replace"))
sys.stderr.write(r.stderr.decode("utf-8", "replace"))
sys.exit(r.returncode)
