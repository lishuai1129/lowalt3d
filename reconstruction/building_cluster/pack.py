from ..common.packing import assemble
from .base import D
from .integrate import remove_old


def build():
    remove_old()
    assemble(D, detailed=True)


if __name__ == "__main__":
    build()
