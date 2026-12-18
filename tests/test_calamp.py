import numpy as np
import pytest

from moraine.api.slc import rslc2amp, calamp, intf


def test_rslc2amp(rslc):
    s = rslc[:, :, 1]
    np.testing.assert_array_almost_equal(rslc2amp(s), np.abs(s), decimal=4)


@pytest.mark.gpu
def test_rslc2amp_gpu(rslc):
    import cupy as cp
    s = rslc[:, :, 1]
    np.testing.assert_array_almost_equal(rslc2amp(s), rslc2amp(cp.asarray(s)).get(), decimal=4)


@pytest.mark.gpu
def test_calamp_gpu(rslc):
    import cupy as cp
    amp = np.abs(rslc[:, :, 0])
    np.testing.assert_array_almost_equal(calamp(amp), calamp(cp.asarray(amp)).get(), decimal=3)


def test_one_image_of_a_stack(rng):
    # one image of a stack is not contiguous in memory
    stack = (rng.standard_normal((5, 6, 3)) + 1j * rng.standard_normal((5, 6, 3))).astype(np.complex64)
    a, b = stack[:, :, 0], stack[:, :, 1]
    amp = np.abs(stack)[:, :, 0]
    np.testing.assert_allclose(rslc2amp(a), np.abs(a), rtol=1e-6)
    np.testing.assert_allclose(calamp(amp), amp / amp.mean(), rtol=1e-5)
    np.testing.assert_allclose(intf(a, b), a * b.conj() / np.abs(a * b), atol=1e-6)
