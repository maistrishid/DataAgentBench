"""Start the stock Datus CLI (installed from PyPI in custom_agents/vendor/datus-venv) with our
runtime patches (see patches.py). Usage: <datus-venv>/bin/python launcher.py <datus cli args>"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from custom_agents.agents.datus import patches  # noqa: E402

patches.install()

from datus.entrypoints import cli_main  # noqa: E402

if __name__ == "__main__":
    sys.argv[0] = "datus"
    sys.exit(cli_main())
