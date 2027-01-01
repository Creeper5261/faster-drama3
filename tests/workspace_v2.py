"""Run the production Edge workflows against the compiled WebUI and a temporary test engine."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from http_service import Engine, serving
import workspace_books
import workspace_production

if __name__ == "__main__":
    for suite in (workspace_books, workspace_production):
        with TemporaryDirectory() as folder, serving(Engine(), preview_library=folder) as backend:
            with subprocess.Popen(
                ["node", "preview.mjs"], cwd=Path(__file__).resolve().parents[1] / "webui",
                env=dict(os.environ, PORT="0", FD3_PORT=str(backend)),
                stdout=subprocess.PIPE, text=True,
            ) as proc:
                try:
                    port = int(proc.stdout.readline().strip().split(":")[-1])
                    suite.exercise(port)
                    print(suite.__name__, "passed", flush=True)
                finally:
                    proc.terminate()
