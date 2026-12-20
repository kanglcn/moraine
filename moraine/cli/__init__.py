from .logging import get_logger
from .utils_ import *
from .zarr_ import *
from .transform import *
from .tnet import *
from .math import *
from .polygon import *
from .load import (load_gamma_flatten_rslc, load_gamma_lat_lon_hgt, load_gamma_look_vector, load_gamma_range,
                   load_gamma_metadata, load_gamma_bperp)
from .load_isce2 import load_isce2_metadata, load_isce2_rslc, load_isce2_geometry, load_isce2_bperp
from .load_gmtsar import load_gmtsar_metadata, load_gmtsar_geometry, load_gmtsar_rslc, load_gmtsar_bperp
from .pc import *
from .ps import *
from .shp import *
from .co import *
from .pl import *
from .dl import *
from .pqm import *
from .pu import *
from .tropo import *
from .tide import *
from .iono import *
from .ts import *
from .export import *
from .plot import *
from .tiles import *


def __getattr__(name):
    # the notebook widget imports anywidget / ipywidgets: only when used, so that the command line starts fast
    if name == 'TileView':
        from .viewer import TileView
        return TileView
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
