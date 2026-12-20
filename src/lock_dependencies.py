"""Freeze the installed runtime dependency closure on Windows Python 3.12."""
import sys
from importlib.metadata import distribution
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from pathlib import Path
if sys.platform != "win32" or sys.version_info[:2] != (3, 12):
    raise RuntimeError("This lock targets Windows Python 3.12")
todo = [(Requirement(line),{''}) for line in Path('requirements.txt').read_text().splitlines() if line]
pins = {}
seen = set()
while todo:
    req, extras = todo.pop()
    if req.marker and not any(req.marker.evaluate({'extra': x}) for x in extras):
        continue
    name = canonicalize_name(req.name)
    dist = distribution(name)
    if dist.version not in req.specifier:
        raise RuntimeError(f'{req} conflicts with installed version {dist.version}')
    pins[name] = dist.version
    key = name,tuple(sorted(req.extras))
    if key in seen:
        continue
    seen.add(key)
    todo.extend((Requirement(x),req.extras|{''}) for x in dist.requires or [])
Path('requirements.lock').write_text('# Windows x64, CPython 3.12; direct and transitive runtime dependencies\n'+
    ''.join(f'{k}=={v}\n' for k,v in sorted(pins.items())),encoding='utf8')
print(len(pins))
