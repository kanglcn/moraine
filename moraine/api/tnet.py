"""Temporal networks: the image pairs of a stack"""


__all__ = ['TempNet', 'check_image_pairs', 'nimage_from_npair']

import math
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from .utils_.errors import ArgumentError

def _imagepair_from_bandwidth(nimages,bandwidth=None):
    if bandwidth is None: bandwidth = nimages
    if bandwidth > nimages:
        raise ArgumentError(f'bandwidth {bandwidth} is larger than the number of images {nimages}')
    ref, sec = np.triu_indices(nimages, 1)
    idx = np.where((sec-ref)<=bandwidth)
    return np.stack((ref[idx], sec[idx]),axis=-1).astype(np.int32)

def check_image_pairs(image_pairs):
    """Raise a ValueError unless the image pairs follow the data conventions.

    The conventions: at least one pair, image indices 0 or larger, every reference index smaller than its
    secondary index, the pairs sorted by reference and then secondary index without duplicates. The error names
    the first pair that breaks them.

    Parameters
    ----------
    image_pairs : np.ndarray
        (n_pairs, 2) int: the reference and secondary image index of each pair
    """
    image_pairs = np.asarray(image_pairs)
    if image_pairs.ndim != 2 or image_pairs.shape[1] != 2:
        raise ArgumentError(f'image pairs must have shape (n_pairs, 2), got {image_pairs.shape}')
    if len(image_pairs) == 0:
        raise ArgumentError('no image pairs')
    if image_pairs.min() < 0:
        raise ArgumentError(f'image indices must be 0 or larger, got {image_pairs.min()}')
    ref, sec = image_pairs[:, 0].astype(np.int64), image_pairs[:, 1].astype(np.int64)
    bad = np.flatnonzero(ref >= sec)
    if len(bad):
        k = bad[0]
        raise ArgumentError(f'the reference index must be smaller than the secondary index: pair {k} is '
                         f'({ref[k]}, {sec[k]})')
    n_images = int(sec.max()) + 1
    bad = np.flatnonzero(np.diff(ref * n_images + sec) <= 0) + 1
    if len(bad):
        k = bad[0]
        raise ArgumentError(f'image pairs must be sorted by reference and then secondary index, without duplicates: '
                         f'pair {k} ({ref[k]}, {sec[k]}) follows ({ref[k - 1]}, {sec[k - 1]})')

def _integer_image_pairs(image_pairs)->np.ndarray:
    """int64 of image pairs (n_pairs, 2) given as integers or as floats of integer values (a text file read by numpy);
    ArgumentError naming the first value that is not an integer, which a cast would truncate."""
    a = np.asarray(image_pairs)
    if a.dtype.kind in 'biu':
        return a.astype(np.int64)
    try:
        f = a.astype(np.float64)
    except (TypeError, ValueError):
        raise ArgumentError(f'image indices must be integers, got {a.dtype} values') from None
    bad = np.argwhere(~(np.isfinite(f) & (f == np.trunc(f))))
    if len(bad):
        where = f' in pair {bad[0][0]}' if f.ndim == 2 else ''
        raise ArgumentError(f'image indices must be integers, got {float(f[tuple(bad[0])])}{where}')
    return f.astype(np.int64)

def _check_linked(image_pairs):
    """ValueError unless the image pairs (n_pairs, 2), checked by `check_image_pairs`, link all the images 0 to the
    largest index."""
    ref, sec = image_pairs[:, 0].astype(np.int64), image_pairs[:, 1].astype(np.int64)
    n_images = int(sec.max()) + 1
    graph = coo_matrix((np.ones(len(ref), np.int8), (ref, sec)), shape=(n_images, n_images))
    _, component = connected_components(graph, directed=False)
    apart = np.flatnonzero(component != component[0])
    if len(apart):
        listed = ', '.join(str(i) for i in apart[:10]) + (', ...' if len(apart) > 10 else '')
        raise ArgumentError(f'the image pairs do not link all the images 0 to {n_images - 1}: {len(apart)} images are not '
                         f'linked to image 0: {listed}')

class TempNet(object):
    """Temporal network: the image pairs (interferograms) of a stack of images.

    Parameters
    ----------
    image_pairs : np.ndarray
        (n_pairs, 2) int: the reference and secondary image index of each pair, of the images 0 to n_images - 1,
        n_images being the largest index + 1; sorted by reference and then secondary index without duplicates,
        every reference index smaller than its secondary index (`check_image_pairs`)
    check_if_valid : bool, default: True
        raise a ValueError unless the image pairs follow these conventions and link all the images (every image
        to every other one through a chain of pairs)
    """
    def __init__(self,image_pairs,check_if_valid=True):
        image_pairs = np.asarray(image_pairs)
        if check_if_valid:
            check_image_pairs(image_pairs)
            _check_linked(image_pairs)
        self._image_pairs = image_pairs.astype(np.int32)
        # the largest index: the last pair need not hold it, e.g. [[0, 1], [0, 3], [1, 2]]
        self._n_images = int(self._image_pairs.max()) + 1 if len(self._image_pairs) else 0
        self._image_pairs_1d = self._image_pairs[:,0]*self._n_images+self._image_pairs[:,1]

    @classmethod
    def from_bandwidth(cls, nimages, bandwidth=None):
        image_pairs = _imagepair_from_bandwidth(nimages,bandwidth)
        return cls(image_pairs,check_if_valid=False)

    @property
    def image_pairs(self):
        return self._image_pairs

    def image_pairs_idx(
        self,
        image_pairs=None,
        ref=None,
        sec=None,
    ):
        """Find image pairs in the network: the row of each pair in `TempNet.image_pairs`, -1 if it is not there.

        Give the pairs either as `image_pairs` or as `ref` and `sec`. Pairs are given as in the network, the
        reference index first: (2, 1) is not found as (1, 2). A pair with an image index outside 0 .. n_images - 1
        is not in the network.

        Parameters
        ----------
        image_pairs : np.ndarray or sequence of pairs, optional
            (n, 2) int: the reference and secondary image index of each pair to find, an array or a list / tuple of
            pairs, e.g. [(0, 1), (1, 2)]
        ref : int or sequence of int, optional
            (n,): the reference image index of each pair to find, if `image_pairs` is not given; an integer (Python
            int or numpy integer such as np.int64) to find one pair
        sec : int or sequence of int, optional
            (n,): the secondary image index of each pair to find; an integer if `ref` is an integer

        Returns
        -------
        np.ndarray or np.int64
            (n,) int64: the row of each pair in `TempNet.image_pairs`, -1 for a pair not in the network; a single
            np.int64 for integer `ref` and `sec`
        """
        single_input = False
        if image_pairs is not None:
            image_pairs = np.asarray(image_pairs)
            if image_pairs.size == 0:
                image_pairs = image_pairs.reshape(0, 2)     # an empty list: no pairs
            ref = image_pairs[:,0]
            sec = image_pairs[:,1]
        else:
            ref_is_int, sec_is_int = isinstance(ref, (int, np.integer)), isinstance(sec, (int, np.integer))
            if ref_is_int or sec_is_int:
                if not (ref_is_int and sec_is_int):
                    raise TypeError('ref and sec must both be integers or both sequences')
                single_input = True
                ref = np.array([ref,]); sec = np.array([sec,])
            else:
                ref = np.array(ref); sec = np.array(sec)
            if len(ref) != len(sec):
                raise ArgumentError(f'ref and sec must have the same length, got {len(ref)} and {len(sec)}')

        query_1d = ref*self._n_images+sec
        mask = np.isin(query_1d,self._image_pairs_1d,invert=True)     # not assume_unique: queries may repeat pairs
        # an index outside 0 .. n_images - 1 can have the code of a pair of the network, e.g. (0, 5) that of (1, 2)
        # with 3 images, also through an overflow of the code
        mask |= (ref < 0) | (ref >= self._n_images) | (sec < 0) | (sec >= self._n_images)
        result = np.searchsorted(self._image_pairs_1d,query_1d)
        result[mask] = -1
        if single_input:
            result = result[0]
        return result

def nimage_from_npair(npair):
    """Number of images of a stack from the number of all its image pairs.

    Parameters
    ----------
    npair : int
        number of image pairs, n (n - 1) / 2 for n images

    Returns
    -------
    int
        number of images n; a ValueError if no number of images has `npair` pairs
    """
    possible_nimage = math.ceil(math.sqrt(2*npair))
    for i in [0,-1,1,-2,2]:
        possible_nimage = possible_nimage+i
        if possible_nimage*(possible_nimage-1) == 2*npair:
            return possible_nimage
    raise ArgumentError('input is not correct value of number of all pairs')
