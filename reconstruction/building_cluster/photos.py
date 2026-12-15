from .base import W
from functools import partial

from ..common.photos import bake as bake_for_stage
bake=partial(bake_for_stage,work=W)
