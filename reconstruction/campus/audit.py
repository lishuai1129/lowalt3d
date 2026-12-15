from ..common.validation import audit
from .base import D

if __name__ == "__main__":
    audit(D, detailed=False)
    from .finish import write_manifest

    write_manifest()
