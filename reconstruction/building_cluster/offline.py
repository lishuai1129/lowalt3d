import sys
from pathlib import Path

from ..common.viewer import build_viewer
from ..paths import BUILDING_CLUSTER

if __name__ == "__main__":
    build_viewer(
        Path(__file__).with_name("viewer.html"), BUILDING_CLUSTER, offline="--light" not in sys.argv
    )
