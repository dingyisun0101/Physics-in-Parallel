from pathlib import Path
import hashlib,json,subprocess,sys
root=Path('/home/acht/Documents/ChatGPT/Science-tools/Physics-in-Parallel')
previous_path=root/'crates/staged-math/docs/qualification/refactor-foundation/20261203T121505284263Z/report.json'
previous=json.loads(previous_path.read_text())
def digest(path):
    with path.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
delta={name:{'before':old,'after':digest(root/name)} for name,old in previous['source_sha256'].items() if digest(root/name)!=old}
assert set(delta)=={'tests/staged-math-consumer/tests/formulations.rs'},delta
completed={command['name'] for command in previous['commands'] if command['exit_code']==0}
remaining=[name for name in previous['consumer_suite_selection']['tests'] if name not in completed]
command=['python3','tests/staged-math-consumer/qualify_refactor.py']
for name in remaining:command+=['--test',name]
print('Continuing unchanged runtime sources; updated only the accepted optional-name assertion; remaining consumer suites:',len(remaining),flush=True)
process=subprocess.Popen(command,cwd=root,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
evidence=None
for line in process.stdout:
    print(line,end='',flush=True)
    if line.startswith('Evidence: '):evidence=root/line.removeprefix('Evidence: ').strip()
status=process.wait()
if evidence is None:raise SystemExit(status or 1)
current=json.loads((evidence/'report.json').read_text())
entries={entry['name']:entry for entry in previous['commands'] if entry['exit_code']==0}
entries.update({entry['name']:entry for entry in current['commands']})
expected=set(previous['consumer_suite_selection']['tests']) | {entry['name'] for entry in previous['commands']} | {'frozen-after'}
report={'format':'staged-math.source-verified-completion.v1','scope':'Intermediate complete CPU correctness gate; no ergonomics/performance round or phase declared complete',
 'preceding_report':str(previous_path.relative_to(root)),'continuation_report':'report.json',
 'only_source_delta':delta,'delta_reason':'The accepted optional-axis-name contract now allows same-index Field association/assignment; incompatible ordered index sets, periodicity, dtype and failure preservation remain checked. No frozen asset or runtime source changed between these runs.',
 'all_expected_commands_passed':set(entries)==expected and all(entry['exit_code']==0 for entry in entries.values()) and current['source_unchanged_during_run'],
 'commands':list(entries.values()),'unique_commands':len(entries),'passed_tests':sum(entry['passed'] for entry in entries.values()),
 'baseline_manifest_before':previous['baseline_manifest_before'],'baseline_manifest_after':current['baseline_manifest_after'],
 'source_sha256':current['source_sha256']}
(evidence/'combined-report.json').write_text(json.dumps(report,indent=2)+'\n')
(evidence/'continuation.py').write_bytes(Path(__file__).read_bytes())
print('Combined coverage:',report['passed_tests'],'tests across',report['unique_commands'],'commands; passed:',report['all_expected_commands_passed'],flush=True)
raise SystemExit(0 if status==0 and report['all_expected_commands_passed'] else 1)
