from functools import partial

from ..common.photos import bake as bake_for_stage
from .base import W

bake = partial(bake_for_stage, work=W)
