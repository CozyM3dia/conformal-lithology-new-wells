"""Builds manuscript/Naskah-Manuskrip.md from the template: {{N:key:fmt}} is replaced by tables/numbers.json[key] formatted with fmt (a Python format spec),
{{T:file}} by the content of tables/file. Every placeholder must resolve; unresolved ones abort the build."""
import json
import re
import sys

ROOT = r"C:\Kuliah\Jurnal Pak Bagus\Jurnal 3"
nums = json.load(open(ROOT + r"\tables\numbers.json"))
s = open(ROOT + r"\manuscript\Naskah-Manuskrip.template.md", encoding="utf8").read()
missing = []


def num(m):
    key, fmt = m.group(1), m.group(2)
    if key not in nums:
        missing.append(key)
        return m.group(0)
    return format(float(nums[key]), fmt)


s = re.sub(r"\{\{N:(.+?):([^:}]+)\}\}", num, s)
s = re.sub(r"\{\{T:([^}]+)\}\}", lambda m: open(ROOT + r"\tables" + "\\" + m.group(1), encoding="utf8").read(), s)
if missing or "{{" in s:
    print("UNRESOLVED:", missing, re.findall(r"\{\{[^}]*\}\}", s))
    sys.exit(1)
open(ROOT + r"\manuscript\Naskah-Manuskrip.md", "w", encoding="utf8").write(s)
print("built", len(s.split()), "words")
