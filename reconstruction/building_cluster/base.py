from functools import partial

from ..common.base import write_pic
from ..paths import BUILDING_CLUSTER as D
from ..paths import workdir

W = workdir(D)
pic = partial(write_pic, W)
