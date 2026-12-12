import subprocess
import sys

result = subprocess.run(
    [".venv\\Scripts\\python.exe", "-m", "pytest", "tests/test_m46_watchlist_store.py", "-v"],
    capture_output=True,
    text=True,
    timeout=30,
    cwd="C:\\Users\\afrit\\Downloads\\atlas_ai_starter"
)
print("STDOUT:", result.stdout[-500:])
print("STDERR:", result.stderr[:200] if result.stderr else "empty")
print("Return code:", result.returncode)