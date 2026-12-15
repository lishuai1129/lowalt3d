import sys
from pathlib import Path

from ..common.viewer import build_viewer
from ..paths import CAMPUS

if __name__ == "__main__":
    build_viewer(Path(__file__).with_name("viewer.html"), CAMPUS, offline="--light" not in sys.argv)
