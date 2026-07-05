import subprocess
import sys

cwd = r'n:\gitt\EdgeWise'

files = [
    'src/edgewise/graph/neo4j_client.py',
    'src/edgewise/graph/extractor.py',
    'src/edgewise/config.py',
    '.env.example',
    'tests/test_extractor.py',
]

commit_message = (
    "fix(graph): fix UNWIND entity collapse bug and add Groq model fallback\n\n"
    "- neo4j_client: _MERGE_ENTITY used scalar $id/$name/$type inside UNWIND loop\n"
    "  causing every row to MERGE the same node (graph corruption). Fixed to\n"
    "  row.id / row.name / row.type property access\n"
    "- extractor: llama3-70b-8192 hardcode was decommissioned, model now sourced\n"
    "  from settings.groq_extraction_model with fallback to llama-3.1-8b-instant\n"
    "  on model_decommissioned error\n"
    "- config: added groq_extraction_model setting (env: GROQ_EXTRACTION_MODEL)\n"
    "- tests: added test_decommissioned_model_retries_on_fallback"
)

# Stage each file individually
for f in files:
    result = subprocess.run(['git', 'add', f], cwd=cwd, capture_output=True, text=True)
    print(f'git add {f}: rc={result.returncode}')
    if result.stdout:
        print('  stdout:', result.stdout.strip())
    if result.stderr:
        print('  stderr:', result.stderr.strip())
    if result.returncode != 0:
        print(f'ERROR: git add failed for {f}')
        sys.exit(1)

print()

# Commit
result = subprocess.run(
    ['git', 'commit', '-m', commit_message],
    cwd=cwd, capture_output=True, text=True
)
print(f'git commit: rc={result.returncode}')
if result.stdout:
    print('  stdout:', result.stdout.strip())
if result.stderr:
    print('  stderr:', result.stderr.strip())
if result.returncode != 0:
    print('ERROR: git commit failed')
    sys.exit(1)

print()

# Push
result = subprocess.run(
    ['git', 'push', '-u', 'origin', 'HEAD'],
    cwd=cwd, capture_output=True, text=True
)
print(f'git push: rc={result.returncode}')
if result.stdout:
    print('  stdout:', result.stdout.strip())
if result.stderr:
    print('  stderr:', result.stderr.strip())
if result.returncode != 0:
    print('ERROR: git push failed')
    sys.exit(1)

print()
print('All done.')
