# 0060 Steps that solve a small problem per point run on the CPU and on the GPU, from one function per point

## Status

Accepted

## Date

2026-12-18

## Context

The steps from the unwrapping on (displacement, DEM error, velocity, corrections of the troposphere, the ionosphere and the
tides, closure correction) had no GPU code. Most of them solve the same small problem at every point, without looking at
other points: the kind of work a GPU is good at, and machines with few CPU cores and a GPU are common. Two kernels of the same
formulas, one for the CPU and one for the GPU, drift apart.

## Decision

- A step that treats every point on its own takes numpy or cupy arrays in the API and `cuda` in the command:
  `pc-su-dem-error`, `unwrap-correct-closure-pc`, `pc-disp`, `pc-reference`, `pc-sc-dem-error`, `pc-velocity`,
  `pc-tropo-era5`, `pc-tropo-gacos`, `pc-tropo-powerlaw`, `pc-solid-tide`, `pc-iono-tec` and `load-gamma-bperp`.
- The formulas are in one function per point (`@ngjit`). The loop over the points on the CPU (`@ngpjit`, `prange`) and the
  CUDA kernel (`@mcuda_jit`, one thread per point, started by `launch_per_point`) call that function and do nothing else.
  Steps that are array operations over the points (`ts.py`) use the array module of their input.
- Work arrays of a kernel have the points as last axis and the points are processed in batches of bounded memory.
- `cuda` is False by default, as in all commands. The examples 05 to 09 run on the CPU.
- What stays on the CPU: the spatial unwrapping (minimum cost flow, one network problem per interferogram) and the L1 fit
  in time of the EMCF (one problem per edge of the network, 1 % of the time of `emcf-pc`).

## Consequences

- The results on the GPU are those of the CPU up to rounding, nan at the same points. Campi Flegrei (336 830 points,
  675 687 candidates): at most 7.6e-6 mm or rad, 4.2e-5 m in the DEM error relative to the neighbourhood.
- Arrays in memory, 1.01 million points, 92 images, seconds on 128 CPU cores, on 16 and on one A100 with the arrays already
  on the GPU:

  | function | 128 cores | 16 cores | A100 |
  |---|---|---|---|
  | `pc_disp` | 0.047 | 0.047 | 0.0007 |
  | `pc_reference` | 0.11 | 0.11 | 0.007 |
  | `pc_sc_dem_error` | 1.35 | 1.36 | 0.027 |
  | `pc_velocity` | 1.88 | 1.89 | 0.025 |
  | `pc_tropo_era5` | 2.20 | 4.92 | 0.13 |
  | `pc_tropo_gacos` | 1.38 | 1.38 | 0.059 |
  | `pc_tropo_powerlaw` | 1.50 | 1.37 | 0.12 |
  | `pc_solid_tide` | 0.11 | 0.57 | 0.018 |
  | `pc_iono_tec` | 0.077 | 0.43 | 0.010 |
  | `bperp` | 0.22 | 0.92 | 0.054 |
  | `pc_su_dem_error` (675 687 points, 91 pairs) | 0.5 | 2.4 | 0.12 |
  | closure correction, the two steps per point (270 pairs) | 0.20 | 1.4 | 0.31 |

  Copying the arrays to the GPU and the result back adds about 0.1 s.
- Commands on files, 10 million points, 92 images, seconds (mean of two runs, one for the closure correction):

  | command | 128 cores | 16 cores | A100 |
  |---|---|---|---|
  | `pc-su-dem-error` | 45 | 66 | 37 |
  | `pc-tropo-powerlaw` | 21 | 37 | 15 |
  | `pc-tropo-era5` | 25 | 52 | 23 |
  | `pc-velocity` | 9.3 | 10 | 9.5 |
  | `pc-sc-dem-error` | 24 | 25 | 27 |
  | `pc-tropo-gacos` | 19 | 18 | 21 |
  | `pc-solid-tide` | 16 | 17 | 17 |
  | `pc-iono-tec` | 18 | 18 | 19 |
  | `pc-disp` | 11 | 10 | 15 |
  | `pc-reference` | 12 | 10 | 15 |
  | `unwrap-correct-closure-pc` | 175 | 146 | 179 |

  Reading, writing and compressing the files takes most of the time of a command: the GPU pays in `pc-su-dem-error`,
  `pc-tropo-powerlaw` and `pc-tropo-era5`, most of all against few cores. More tasks at a time on the GPU do not change it.
- For the 336 830 points of Campi Flegrei every command is slower on the GPU (3 to 6 s instead of 1 to 4 s, the closure
  correction 13 s instead of 6 s): starting the GPU worker takes about 3 s.

## Do not

- Do not write the formulas of a step twice, once for numba and once for CUDA.
- Do not let a kernel depend on `min`, `max` or comparisons to pass nan on: they do not on the GPU; test for it.
- Do not raise an error inside a `prange` loop: numba then runs the loop on one core. Mark the point and raise after the loop
  (the tests fail when numba reports such a loop).
