# Install

moraine is a Python package (>= 3.11). Everything runs on the CPU with numba; the GPU packages are optional
and make the heavy steps (phase linking, deep learning filters, coherence) many times faster.

## CPU only

```bash
pip install moraine
```

or, with conda:

```bash
conda install -c conda-forge moraine
```

## GPU (CUDA)

The GPU code needs cupy and numba-cuda, which have to match the CUDA driver of the machine.
Find the highest CUDA version the driver supports:

```bash
nvidia-smi
```

```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 525.105.17   Driver Version: 525.105.17   CUDA Version: 12.0     |
+-----------------------------------------------------------------------------+
```

Install the packages for that version (here 11.8 as an example) with conda, then moraine:

```bash
conda install -c "nvidia/label/cuda-11.8.0" cuda-toolkit
conda install -c conda-forge cupy numba-cuda cuda-version=11.8
pip install moraine
```

!!! note "How moraine finds the GPU"
    moraine uses a GPU only when `CUDA_VISIBLE_DEVICES` is set to a non-empty value; without it every
    command runs on the CPU (`cuda = false`). GPU commands start one worker process per listed GPU; list fewer
    GPUs to leave some free. numba-cuda finds the CUDA libraries through the activated conda environment
    (`CONDA_PREFIX`) or `CUDA_HOME`; when a script calls the python of an environment without activating it,
    moraine sets `CUDA_HOME` to that environment.

## Deep learning filters

`n2f`, `n2fs3d` and `n2ft` need [PyTorch](https://pytorch.org/get-started/locally/) and the trained models:

```bash
pip install 'moraine[dl]'        # or install torch for your CUDA version following the PyTorch guide
python -c "import moraine; moraine.download_dl_model()"
```

The models are downloaded once into the package directory (`moraine/dl_model/`). They are published under
CC BY-NC-SA 4.0; the code is GPL-3.0-or-later.

## Troposphere from ERA5

`download-era5` and `pc-tropo-era5` ([06 troposphere](../workflows/06_troposphere.md)) need h5py, and cdsapi for the
downloads from the Copernicus Climate Data Store (`source = "cds"`, with an account of your own; the default, the NSF
NCAR archive, needs none):

```bash
pip install 'moraine[era5]'
```

## ISCE2 stacks

Loading stacks of ISCE2 topsStack ([01 for ISCE2](../workflows/01_load_isce2.md)) needs rasterio, not ISCE2 itself:

```bash
pip install 'moraine[isce2]'
```

## GAMMA

Loading GAMMA results (`load-gamma-*`) runs GAMMA programs (`create_offset`, `phase_sim_orb`, `mkgrid`, `pt2geo`,
`geocode`, `base_calc`), which must be on `PATH`. Nothing else needs GAMMA, except `gamma-mcf-pt`, a wrapper of its
`mcf_pt`: the unwrapping of `mcf-pc` and `emcf-pc` is moraine's own.

## Development mode

```bash
git clone git@github.com:kanglcn/moraine.git
cd moraine
pip install -e '.[dev,dl,docs]'
pytest -m "not slow"             # tests needing the sample data, a GPU, GAMMA or the models are skipped
mkdocs serve                     # this manual, at http://127.0.0.1:8000/
```

See [Developing moraine](../development.md) for how changes are made and validated.

## Check

```bash
moraine list                     # the processing commands
moraine emi --help               # the arguments of one command
python -c "import moraine; print(moraine.__version__)"
```
