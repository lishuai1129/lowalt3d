from pathlib import Path

from ..common.viewer import serve
from ..paths import CAMPUS

if __name__ == "__main__":
    serve(Path(__file__).with_name("viewer.html"), CAMPUS)
