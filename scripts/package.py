"""Stage one native binary or assemble a complete distribution in dist/."""
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

out = Path("dist")
metadata = json.loads(subprocess.check_output(
    ["cargo", "metadata", "--no-deps", "--locked", "--format-version=1"]
))
tag = "v" + metadata["packages"][0]["version"]


def package():
    profile = sys.argv[1]
    out.mkdir(exist_ok=True)
    if profile == "assemble":
        binaries = {f"jingwei-{os}-{arch}" + (".exe" if os == "windows" else "")
                    for os in ("windows", "macos", "linux") for arch in ("x86_64", "aarch64")}
        if {p.name for p in out.iterdir()} != binaries:
            sys.exit("Missing or unexpected release binaries")
    else:
        windows = platform.system() == "Windows"
        exe = Path(metadata["target_directory"]) / profile / ("jingwei.exe" if windows else "jingwei")
        subprocess.run([exe, "--help"], check=True, stdout=subprocess.DEVNULL)
        if subprocess.check_output([exe, "--version"], text=True).strip() != "jingwei " + tag[1:]:
            sys.exit("Wrong binary version")
        shutil.copyfile(exe, out / sys.argv[2])
    shutil.copyfile("settings.example.json", out / "settings.example.json")
    for name in ("install.sh", "install.ps1"):
        script = (Path("scripts") / name).read_text(encoding="utf8")
        (out / name).write_bytes(script.replace("@TAG@", tag).encode())
    with (out / "SHA256SUMS").open("wb") as sums:
        for file in sorted(out.iterdir()):
            if file.name != "SHA256SUMS":
                digest = hashlib.sha256(file.read_bytes()).hexdigest()
                sums.write(f"{digest}  {file.name}\n".encode())


if __name__ == "__main__":
    package()
