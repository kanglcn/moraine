# 0062 The phase of the flat earth and the topography is computed from the orbits by moraine

## Status

Accepted

## Date

2026-12-18

## Context

`load-gamma-flatten-rslc` ran two programs of GAMMA for every image, `create_offset` and `phase_sim_orb`: 118 s of the
148 s of the load of Campi Flegrei, and one file of simulated phases per image in the scratch directory. The same phase is
needed for other processors (GMTSAR gives images that are not flattened), and moraine has the geometry already: the
perpendicular baselines find the satellite of every image at the zero Doppler time of every pixel (decision 0044).

An image resampled to the grid of the reference has at the pixel P the phase -4 pi/wavelength R_j(P) of its own slant
range: the resampling moves the values and leaves their phase.

## Decision

- The images are multiplied by exp(i 4 pi/wavelength (R_j(P) - R_ref(P))), both ranges from the orbit state vectors, each
  at its own zero Doppler time, to the longitude, latitude and height of the pixel: the coordinates every later step uses.
- `moraine.api.utils_.orbit.slant_range` gives the range of one image to points, whatever the processor, on the CPU and
  on the GPU with one function per point (decision 0060); the wavelength is that of the reference image.
- `load-gamma-flatten-rslc` takes the coordinate rasters of `load-gamma-lat-lon-hgt` instead of the height file of GAMMA
  and a scratch directory, so it runs after that step. No GAMMA program is needed for it.
- A task is one chunk of pixels with all images, one image after the other: the range of the reference is computed once,
  and the memory does not grow with the number of images. Four tasks at a time by default, as most of the time is
  reading and writing.
- An image whose size is not that of the reference is an error.

## Consequences

- The images differ from those of `phase_sim_orb` by one phase per image, 1.9 mrad per meter of perpendicular
  baseline on Campi Flegrei (0.26 rad at most), which a reference area removes, and besides it by at most 0.009 rad on Campi Flegrei (92 images, standard deviation
  up to 0.0042) and 0.0165 rad on the ALOS-2 sample (17 images). The rest is proportional to the perpendicular
  baseline: `phase_sim_orb` places a pixel at the range and time of the par file of the reference, the coordinates have
  the offsets of the geocoding `diff_par` (decision 0044). The pixels without value are the same.
- The pipelines 02 to 09 on Campi Flegrei from both stacks: the same DS candidates, 336 851 and 336 791 refined points,
  336 044 of them common (the deep learning filter is not exactly invariant to a constant phase). At the common points
  the median difference of the velocity is -0.002 mm per year and 99 % are within 0.003; 0.14 % of the points, single ones
  of low coherence, differ by 2 pi in some image. Two runs from the stack of `phase_sim_orb` (same data, earlier code)
  differ in the same way: 336 791 and 336 830 points, 2 pi at 0.04 %.
- Campi Flegrei (981 x 4160 x 92): 8 s instead of 110 to 126 s, the whole load 30 s. 32 million pixels, 24 images (6 GB
  in, 6 GB out), 128 cores: 12 s and 0.9 GB of memory with the default four threads, 34 s and 0.6 GB with one, 11 s and
  1.2 GB with eight; 18 s on 16 cores. A GPU does not help, as the time is that of the files: 33 s with one (one task at
  a time), 13 s with four; the results agree to 1e-6.
- Own pipeline files and scripts with the old arguments of the command stop with an unknown argument.

## Do not

- Do not take the ranges of the images from their par files (near range and sample spacing): that is the range of the
  reference for every image.
- Do not flatten images that the processor has flattened (ISCE2 topsStack, decision 0061).
