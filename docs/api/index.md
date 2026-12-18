# Python API

`import moraine as mr` gives the array functions: algorithms on numpy arrays (CPU, numba) or cupy arrays
(GPU) in memory, grouped by processing stage in the modules of `moraine.api` (decision 0041) and re-exported as `mr.<name>`.
Most functions accept both kinds of array and return the same kind.

```python
import numpy as np
import moraine as mr
import moraine.api.utils_

ph = mr.emi(coh)                          # numpy in, numpy out
if moraine.api.utils_.is_cuda_available():
    import cupy as cp
    ph_gpu = mr.emi(cp.asarray(coh))      # cupy in, cupy out
```

One call processes one unit: an image or image pair of the whole scene, or a block of pixels / points with
their whole time series (plus a halo where neighbours are needed). For data larger than memory the
[command line](../cli/index.md) maps these functions over zarr chunks with its executor.

The foundations (`pc`, `tnet`, `polygon`, `slc`) serve every stage; the stages (`ps`, `ds`, `dl`, `pqm`, `unwrap`,
`tropo`, `tide`, `iono`, `ts`) follow the processing chain.

| module | topic | main names |
|---|---|---|
| [pc](pc.md) | point clouds: indices (grid / hilbert), sorting, set operations, raster <-> point cloud, R-tree for bounding box queries | `pc_hix`, `pc_gix`, `pc_sort`, `pc_union`, `ras2pc`, `pc2ras`, `HilbertRtree` |
| [tnet](tnet.md) | temporal network: image pairs | `TempNet`, `check_image_pairs` |
| [polygon](polygon.md) | polygon GeoJSON files, point in polygon | `read_polygons`, `write_polygons`, `polygons_contain` |
| [slc](slc.md) | SLC amplitude, amplitude calibration, interferograms, multilooking | `rslc2amp`, `calamp`, `intf` |
| [ps](ps.md) | amplitude dispersion index for PS selection | `amp_disp` |
| [ds](ds.md) | distributed scatterers: statistically homogeneous pixels (KS test), coherence matrices, phase linking (EMI), DS temporal coherence | `select_shp`, `emperical_co_pc`, `uncompress_coh`, `emi`, `ds_temp_coh`, `emperical_co_emi_temp_coh_pc` |
| [dl](dl.md) | deep learning filters and model download | `n2f`, `n2fs3d`, `n2ft`, `download_dl_model` |
| [pqm](pqm.md) | pixel quality: temporal coherence, also with the DEM error relative to the neighbourhood | `temp_coh`, `pc_su_dem_error` |
| [unwrap](unwrap.md) | Delaunay triangulation, minimum cost flow, EMCF, phase closure correction, GAMMA `mcf_pt` | `delaunay`, `mcf_pc`, `emcf_pc`, `unwrap_correct_closure_pc` |
| [tropo](tropo.md) | tropospheric delay of points: ERA5, GACOS, power law of the height | `pc_tropo_era5`, `pc_tropo_gacos`, `pc_tropo_powerlaw` |
| [tide](tide.md) | solid earth tides of points | `pc_solid_tide`, `solid_tide` |
| [iono](iono.md) | ionosphere of points from global maps of the electron content | `pc_iono_tec`, `read_ionex` |
| [ts](ts.md) | deformation products of point clouds: spatial reference, displacement, DEM error, velocity | `pc_reference`, `pc_disp`, `pc_sc_dem_error`, `pc_velocity` |
| [utils](utils.md) | numba decorators, GPU detection, numpy / cupy dispatch (`moraine.api.utils_`, not re-exported) | `is_cuda_available`, `get_array_module` |

Each page shows the signature and the docstring of every public function (shapes, dtypes, units, defaults) and
short examples on synthetic data that run when this manual is built, so they are known to work with the
version documented. The data conventions shared by all functions are in the [data contract](../contracts/data.md).
