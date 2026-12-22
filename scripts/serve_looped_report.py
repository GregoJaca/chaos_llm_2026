"""Serve the looped_report delivery directory over HTTP (Tailscale).

Usage:
  python scripts/serve_looped_report.py [--port N]

The served root is the repo's `looped_report/` directory, so the delivery
links written in the report markdown resolve as intended:

  http://<tailnet-ip>:8898/looped_report.pdf
  http://<tailnet-ip>:8898/looped_report.html
  http://<tailnet-ip>:8898/looped_rp_suite.zip

(Each URL maps to `looped_report/looped_report.pdf`, etc.)

The server binds 0.0.0.0 so it is reachable through the machine's Tailscale
IP. Port can be overridden with --port or the LOOPED_REPORT_PORT env var.
If the port is already taken the script exits without disturbing the
existing listener.
"""

import os
import socket
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
REPORT_DIR = os.path.join(REPO, "looped_report")

DEFAULT_PORT = 8898


def log(msg):
    print(msg, flush=True)


def port_in_use(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1.0)
    try:
        return s.connect_ex(("127.0.0.1", port)) == 0
    finally:
        s.close()


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        kwargs.setdefault("directory", REPORT_DIR)
        super().__init__(*args, **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store, max-age=0")
        self.send_header("Pragma", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        log("%s - %s" % (self.address_string(), fmt % args))


class Server(ThreadingHTTPServer):
    # Windows: SO_REUSEADDR (set by allow_reuse_address=1) lets a second
    # process hijack the same port; bind exclusively instead.
    allow_reuse_address = False


def main():
    port = DEFAULT_PORT
    args = sys.argv[1:]
    if "--port" in args:
        port = int(args[args.index("--port") + 1])
    else:
        env_port = os.environ.get("LOOPED_REPORT_PORT")
        if env_port:
            port = int(env_port)

    if not os.path.isdir(REPORT_DIR):
        log("! report directory not found: %s" % REPORT_DIR)
        return 1
    for name in ("looped_report.pdf", "looped_report.html", "looped_rp_suite.zip"):
        if not os.path.isfile(os.path.join(REPORT_DIR, name)):
            log("! missing delivery file: %s" % os.path.join(REPORT_DIR, name))
            return 1

    if port_in_use(port):
        log("port %d already in use - another instance is running, exiting" % port)
        return 0

    srv = Server(("0.0.0.0", port), Handler)
    srv.daemon_threads = True
    log("serving %s on port %d (urls like http://<tailnet-ip>:%d/looped_report.pdf)" % (REPORT_DIR, port, port))
    srv.serve_forever()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
