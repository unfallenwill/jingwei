"""Check local Markdown links and the minimal configuration example."""
import json
from pathlib import Path
import re

matched = False
for path in [Path("README.md"), *Path("docs").glob("*.md")]:
    text = path.read_text(encoding="utf8")
    for target in re.findall(r'\]\(([^)# ]+)', text):
        if "://" not in target and not (path.parent / target).is_file():
            raise SystemExit(f"{path}: broken link {target}")
    for block in re.findall(r'```json\n(.*?)\n```', text, re.S):
        example = json.loads(block)
        if path.name == "configuration.md" and "YOUR_FAST_MODEL" not in block:
            matched = True
            assert example == json.loads(Path("settings.example.json").read_text())
assert matched, "Missing minimal configuration example"
