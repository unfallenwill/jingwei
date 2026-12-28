"""Exercise the shipped installers against a temporary HTTP release and model."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

windows = os.name == "nt"
dist = Path("dist").resolve()
asset = next(dist.glob("jingwei-*"))
actions = [
    ("Grep", {"pattern": "before", "path": "a.txt"}),
    ("Read", {"path": "a.txt"}),
    ("Edit", {"path": "a.txt", "old": "before", "new": "after"}),
]


class Server(SimpleHTTPRequestHandler):
    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert self.path == "/v1/messages" and req["model"] == "org/test"
        assert self.headers["x-api-key"] == secret
        if actions:
            tool, args = actions.pop(0)
            block = dict(type="tool_use", name=tool, id=tool, input=args)
        else:
            block = dict(type="text", text="done")
        body = json.dumps(dict(content=[block], usage={}, stop_reason="end_turn")).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run(cmd, ok=True):
    r = subprocess.run(cmd, env=env, cwd=root, stdin=subprocess.DEVNULL,
                       capture_output=True, timeout=60)
    assert secret.encode() not in r.stdout + r.stderr
    assert (r.returncode == 0) == ok, (cmd, r.stdout, r.stderr)
    return r.stdout.strip()


def install(interactive=False, ok=True):
    name = "install.ps1" if windows else "install.sh"
    script = (dist / name).read_text().replace(
        "https://github.com/unfallenwill/jingwei/releases/download/$tag", url)
    assert url in script and "releases/download" not in script
    if windows:
        # Redirect only persistent PATH writes into an isolated test key.
        script = script.replace("::CurrentUser.CreateSubKey('Environment')",
                                "::CurrentUser.CreateSubKey($env:TEST_KEY)")
        assert "::CurrentUser.CreateSubKey($env:TEST_KEY)" in script
        if interactive:
            script = script.replace("![Environment]::UserInteractive -or [Console]::IsInputRedirected", "$false")
            script = """
$answers = [Collections.Queue]::new()
'y', $env:TEST_URL, 'org/test' | ForEach-Object { $answers.Enqueue($_) }
function Read-Host($prompt, [switch]$AsSecureString) {
    if ($AsSecureString) { return ConvertTo-SecureString $env:TEST_SECRET -AsPlainText -Force }
    $answers.Dequeue()
}
""" + script
        script = "$ErrorActionPreference='Stop'\n" + script + """
if (!(Test-Path "HKCU:\\$env:TEST_KEY")) { throw 'Missing PATH registry key' }
$path = (Get-ItemProperty "HKCU:\\$env:TEST_KEY").Path
if (($path -split ';').Count -ne 1 -or !($env:Path -split ';' -contains $path)) { throw 'PATH' }
"""
        (root / name).write_text(script)
        run([sys.argv[1], "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", name], ok)
    else:
        script = script.replace("/dev/tty", "/dev/null/tty" if not interactive else "/dev/tty")
        (root / name).write_text(script)
        if interactive:
            import pty
            import select
            pid, fd = pty.fork()
            if not pid:
                os.chdir(root)
                os.execvpe("sh", ["sh", name], env)
            log = b""
            for prompt, value in [(b"[Y/n]", "y"), (b"Base URL", url),
                                  (b"Model ID", "org/test"), (b"(hidden)", secret)]:
                while prompt not in log:
                    assert select.select([fd], [], [], 15)[0], log
                    data = os.read(fd, 4096)
                    assert data, log
                    log += data
                os.write(fd, value.encode() + b"\n")
            while select.select([fd], [], [], 15)[0]:
                try:
                    data = os.read(fd, 4096)
                except OSError:
                    break
                if not data:
                    break
                log += data
            os.close(fd)
            assert secret.encode() not in log and os.waitpid(pid, 0)[1] == 0, log
        else:
            run(["sh", name], ok)


def check():
    install()
    assert json.loads(config.read_bytes()) == json.loads((dist / "settings.example.json").read_bytes())
    if not windows:
        assert config.stat().st_mode & 0o777 == 0o600
    config.unlink()
    install(interactive=True)
    saved = config.read_bytes()
    assert json.loads(saved)["providers"]["main"]["api_key"] == secret
    (root / "a.txt").write_bytes(b"before\r\n")
    assert run([exe, "change file"]) == b"done"
    assert not actions and (root / "a.txt").read_bytes() == b"after\r\n"
    assert run([exe, "--list"])
    exe.write_bytes(b"old")
    install()
    assert config.read_bytes() == saved
    assert run([exe, "--continue", "continue"]) == b"done"
    original = exe.read_bytes()
    assert original == asset.read_bytes()
    sums = dist / "SHA256SUMS"
    data = sums.read_bytes()
    try:
        for invalid in (data + data, b"", data.replace(asset.name.encode(), b"missing")):
            sums.write_bytes(invalid)
            install(ok=False)
        sums.write_bytes(data)
        asset.unlink()
        install(ok=False)
        assert exe.read_bytes() == original
        asset.write_bytes(b"corrupt")
        install(ok=False)
        assert exe.read_bytes() == original and config.read_bytes() == saved
        run([exe, "--version"])
    finally:
        sums.write_bytes(data)
        asset.write_bytes(original)


secret = 'fake"&\\test'
with tempfile.TemporaryDirectory() as temp, ThreadingHTTPServer(
    ("127.0.0.1", 0), partial(Server, directory=str(dist))
) as server:
    url = "http://127.0.0.1:" + str(server.server_port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    root = Path(temp) / "test 空格"
    root.mkdir()
    exe = root / ("Programs/jingwei/jingwei.exe" if windows else ".local/bin/jingwei")
    config = root / ".jingwei/settings.json"
    env = dict(os.environ, HOME=str(root), USERPROFILE=str(root), LOCALAPPDATA=str(root),
               TEST_URL=url, TEST_SECRET=secret, TEST_KEY="Software\\JingweiTest-" + root.parent.name)
    # Let each PowerShell edition discover its own built-in modules.
    for name in list(env):
        if name.lower() == "psmodulepath":
            del env[name]
    try:
        check()
    finally:
        if windows:
            import winreg
            try:
                winreg.DeleteKey(winreg.HKEY_CURRENT_USER, env["TEST_KEY"])
            except FileNotFoundError:
                pass
        server.shutdown()
