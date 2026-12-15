from ..common.packing import assemble
from .base import D


def build():
    assemble(D, detailed=False)


if __name__ == "__main__":
    build()
