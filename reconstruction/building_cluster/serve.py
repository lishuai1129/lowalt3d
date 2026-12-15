from pathlib import Path

from ..common.viewer import serve
from ..paths import BUILDING_CLUSTER

if __name__ == "__main__":
    serve(Path(__file__).with_name("viewer.html"), BUILDING_CLUSTER)
