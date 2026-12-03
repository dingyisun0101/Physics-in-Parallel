"""Remove only completed task test executables, preserving dependency libraries and release artifacts."""
from pathlib import Path
import hashlib, importlib.util, json, os, re
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
directory=(root/'target/staged-build/debug/deps').resolve()
stems={p.stem for p in (root/'tests/staged-math-consumer/tests').glob('*.rs')}
stems.update(p.stem for p in (root/'tests/staged-consumer/tests').glob('*.rs'))
stems.add('staged_math')
running=set()
for process in Path('/proc').iterdir():
    if process.name.isdigit():
        try: running.add((process/'exe').resolve(strict=True))
        except (OSError,RuntimeError): pass
removed=[]
skipped=[]
for path in directory.iterdir():
    match=re.fullmatch(r'(.+)-[0-9a-f]{16}',path.name)
    if not match or match[1] not in stems or path.is_symlink() or not path.is_file(): continue
    if path.resolve() in running:
        skipped.append(str(path.relative_to(root)))
        continue
    with path.open('rb') as stream:
        if stream.read(4)!=b'\x7fELF': continue
        stream.seek(0)
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    entry={'path':str(path.relative_to(root)),'bytes':path.stat().st_size,'sha256':digest}
    path.unlink()
    removed.append(entry)
spec=importlib.util.spec_from_file_location('qualification',root/'tests/staged-math-consumer/qualify_algebra.py')
qualification=importlib.util.module_from_spec(spec)
spec.loader.exec_module(qualification)
incremental=[]
for stem in stems: incremental.extend(qualification.prune_test_incremental(stem))
report={'scope':'completed ELF test executables in the dedicated task debug/deps directory; sources, frozen baselines, dependency libraries and release artifacts preserved',
        'executables':removed,'incremental':incremental,'running_executables_skipped':skipped}
Path('/tmp/staged-structure-artifact-cleanup.json').write_text(json.dumps(report,indent=2)+'\n')
print('Removed',len(removed),'completed executables;',sum(p['bytes'] for p in removed)/2**30,'GiB; skipped',len(skipped),'running executables')
