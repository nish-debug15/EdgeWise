import subprocess

cwd = r'n:\gitt\EdgeWise'

# Check recent log
r = subprocess.run(['git', 'log', '--oneline', '-5'], cwd=cwd, capture_output=True, text=True)
print('=== Recent commits ===')
print(r.stdout)

# Check diff for the specific files vs HEAD
files = [
    'src/edgewise/graph/neo4j_client.py',
    'src/edgewise/graph/extractor.py',
    'src/edgewise/config.py',
    '.env.example',
    'tests/test_extractor.py',
]
r = subprocess.run(['git', 'diff', 'HEAD', '--', *files], cwd=cwd, capture_output=True, text=True)
print('=== Diff of target files vs HEAD ===')
print(r.stdout if r.stdout else '(no diff — files match HEAD)')

# Check diff including cached/staged
r = subprocess.run(['git', 'diff', '--cached', '--', *files], cwd=cwd, capture_output=True, text=True)
print('=== Staged diff of target files ===')
print(r.stdout if r.stdout else '(nothing staged for those files)')
