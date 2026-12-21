# 0064 Neighbouring subswaths of GMTSAR are joined when they are loaded, with one seam for all images

## Status

Accepted

## Date

2026-12-20

## Context

An area can lie in two or three subswaths of Sentinel-1. topsStack of ISCE2 and GAMMA join the images of the subswaths;
GMTSAR joins the interferograms only (`merge_batch.csh`): the filtered phase with 8 by 2 looks, the coherence and the mask.
PS, DS and phase linking need the images, so stacks of GMTSAR (decision 0063) stayed separate.

Facts, measured on the subswaths F1, F2 and F3 of Ridgecrest (2 dates):

- The grids of the reference images lie a whole number of samples and lines apart (to 2e-4): all subswaths are sampled at
  the same clock. No resampling is needed. `SC_clock_start` is kept to 1e-10 days only, 0.01 lines; `clock_start` to 1e-12.
- Neighbours overlap by about 1400 samples. The near one has data in the first 920 to 930 of them, the far one from 380
  to 420 on: the burst edges differ from line to line, the centre of the overlap has data of both on all lines.
- In one image the two values of a pixel are not coherent (0.03, as noise): a subswath sees a point at another time of its
  burst, with another Doppler frequency.
- The phases of the interferograms agree: the far one minus the near one is 0.003 and 0.006 rad in the mean, with no trend
  along or across the track.

## Decision

- `swath_dir` of the `load-gmtsar-*` commands is one directory or a list of 2 or 3 neighbours with the same dates and
  reference. The grid starts at the first line of all subswaths and at the first sample of the nearest one; `window` counts
  on it. With one directory nothing changes.
- The seam is the centre column of the overlap, the same for all lines and all images. The overlap is not averaged.
- The coordinates come from `trans.dat` of the subswath of the pixel; the orbits are those of the nearest subswath (all are
  parts of one orbit).
- The phase is compared at the seam in the interferogram of every image with the reference, and logged; a step above
  0.1 rad that is known to a third of it gives a warning. It is not corrected.

## Consequences

- The joint stack has the values of the stacks of the single subswaths: on Ridgecrest (13069 by 68232 pixels, 2 dates) the
  coordinates and look vectors are identical and the phases agree to 3e-8 rad.
- Its interferogram agrees with that of GMTSAR (standard deviation 0.04 to 0.07 rad before its filter), besides a constant
  of 0.04 to 0.05 rad, the phase of one sample: GMTSAR flattens with the ranges of the samples counted from 1
  (decision 0063). It is gone relative to a reference area.
- At most 0.9 GB of memory with 4 threads, as for one subswath; metadata 66 s, geometry 117 s, images 57 s, baselines 94 s.
- Where only one subswath has lines, the part of the overlap beyond the seam is nan.
- The later steps were not run on a stack with a seam: there was none with many dates.

## Do not

- Do not average the overlap of the images, and do not choose the subswath image by image: the pixels would lose their
  phase history.
- Do not join subswaths that were aligned to different references.
