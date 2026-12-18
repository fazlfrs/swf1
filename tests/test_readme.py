"""Every Python example in the README must run and print what the README says."""
import re
from pathlib import Path


README = Path(__file__).parents[1] / "README.md"


def test_examples(capsys):
    blocks = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.S)
    assert blocks
    namespace = {}
    for block in blocks:
        exec(compile(block, "README.md", "exec"), namespace)
        printed = capsys.readouterr().out.split()
        assert printed == " ".join(re.findall(r"print\(.*\)\s+# (.*)", block)).split()
