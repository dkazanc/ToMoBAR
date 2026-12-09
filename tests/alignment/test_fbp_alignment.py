"""One-pass FBP alignment, validation, cleanup and real ASTRA integration."""

import numpy as np
import pytest
from scipy.ndimage import shift as image_shift

import tomobar.alignment as module
from tests.alignment.test_alignment import AlignmentRec
from tomobar.geometry import Parallel3DGeometry, Volume3DGeometry


@pytest.fixture
def fbp_alignment(monkeypatch):
    rec = AlignmentRec()
    rec.num_subsets = 1
    rec._prepare_inputs = lambda data, **kw: (data.copy(), None)
    rec._finish_reconstruction = lambda volume, **kw: volume.copy()

    class Direct:
        def __init__(self):
            self.projection_geometry = rec.projection_geometry
            self.calls = []
            self.closed = False
            self.fail_at = None

        def replace_geometry(self, geometry):
            self.projection_geometry = geometry

        def FBP(self, data, **options):
            self.calls.append((data.copy(), self.projection_geometry, options.copy()))
            if len(self.calls) == self.fail_at:
                raise RuntimeError("FBP failed")
            return np.full((2, 4, 4), -1, dtype=np.float32)

        def close(self):
            self.closed = True

    direct = Direct()
    monkeypatch.setattr(module, "_make_fbp_reconstructor", lambda owner: direct)
    motion = np.array([[2, -1], [-1, 2], [-1, -1]])
    measured = np.stack(
        [
            image_shift(rec.target[:, i, :], (dy, dx), order=0)
            for i, (dx, dy) in enumerate(motion)
        ],
        axis=1,
    )
    return rec, direct, measured, motion


@pytest.mark.parametrize("method", ["FBP", "FBP3d_tomobar"])
@pytest.mark.parametrize("nonnegativity", [True, False])
def test_fbp_alignment_updates_geometry_and_reconstructs_final_image(
    fbp_alignment, method, nonnegativity
):
    rec, direct, measured, motion = fbp_alignment
    before = measured.copy()
    options = {"cutoff_freq": 0.5, "nonnegativity": nonnegativity}
    result = module.align(
        rec,
        measured,
        xp=np,
        reconstruction_method=method,
        iterations=5,
        taper=False,
        tolerance=0.01,
        solver_options=options,
    )
    np.testing.assert_allclose(result.shifts, -motion, atol=0.1)
    np.testing.assert_array_equal(measured, before)
    assert result.converged
    assert result.state is None and not hasattr(rec, "state")
    assert not rec.calls  # No iterative solver updates.
    assert direct.closed
    assert len(direct.calls) == len(result.convergence) + 1
    assert direct.calls[-1][1] is result.geometry
    for data, _, controls in direct.calls:
        np.testing.assert_array_equal(data, before)
        assert controls == {
            "cutoff_freq": 0.5,
            "clear_gpu_cache": True,
            "recon_mask_radius": None,
        }
    np.testing.assert_array_equal(result.image, 0 if nonnegativity else -1)
    assert options == {"cutoff_freq": 0.5, "nonnegativity": nonnegativity}


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"reconstruction_iterations": 2}, ValueError),
        ({"final_reconstruction_iterations": 2}, ValueError),
        ({"initial": np.ones((2, 4, 4))}, ValueError),
        ({"regularisation": object()}, ValueError),
        ({"solver_options": {"weights": np.ones((1, 1, 1))}}, TypeError),
        ({"solver_options": {"lipschitz_constant": 1.0}}, TypeError),
        ({"solver_options": {"nonnegativity": "yes"}}, TypeError),
    ],
)
def test_fbp_rejects_iterative_settings_before_geometry_changes(
    fbp_alignment, kwargs, error
):
    rec, direct, measured, _ = fbp_alignment
    with pytest.raises(error, match="FBP|nonnegativity"):
        module.align(rec, measured, xp=np, reconstruction_method="FBP", **kwargs)
    assert not direct.calls and rec.geometry_version == 0


def test_fbp_rejects_subsets(fbp_alignment):
    rec, direct, measured, _ = fbp_alignment
    rec.num_subsets = 2
    with pytest.raises(ValueError, match="num_subsets=1"):
        module.align(rec, measured, xp=np, reconstruction_method="FBP")
    assert not direct.calls


def test_failed_fbp_closes_projector_and_restores_original_geometry(fbp_alignment):
    rec, direct, measured, _ = fbp_alignment
    original = rec.projection_geometry
    direct.fail_at = 2
    with pytest.raises(RuntimeError, match="FBP failed"):
        module.align(rec, measured, xp=np, reconstruction_method="FBP", taper=False)
    assert rec.geometry_version > 0
    assert rec.projection_geometry is original
    assert direct.closed


@pytest.mark.parametrize("method", ["FBP", "FBP3d_tomobar"])
def test_cuda_fbp_alignment_padding_axes_and_final_crop(gpu, method):
    from tomobar.reconstruction.direct import DirectReconstructor
    from tomobar.reconstruction.iterative import IterativeReconstructor

    cp = gpu
    z, y, x = cp.mgrid[:12, :32, :32]
    truth = (
        cp.exp(-((x - 12) ** 2 + (y - 14) ** 2 + (z - 4) ** 2) / 12)
        + 0.6 * cp.exp(-((x - 21) ** 2 + (y - 20) ** 2 + (z - 8) ** 2) / 8)
    ).astype(cp.float32)
    angles = np.linspace(0, np.pi, 45, endpoint=False)
    offsets = np.column_stack((0.7 * np.sin(3 * angles), 0.5 * np.cos(2 * angles)))
    offsets -= offsets.mean(axis=0)
    scan = Parallel3DGeometry.tomography(angles=angles, detector_shape=(12, 44))
    grid = Volume3DGeometry(truth.shape)
    with IterativeReconstructor(
        projection_geometry=Parallel3DGeometry.tomography(
            angles=angles, detector_shape=(12, 44), detector_shifts=offsets
        ),
        volume_geometry=grid,
    ) as generator:
        measured = generator.forward(truth)
    before = measured.copy()
    supplied = cp.ascontiguousarray(measured.swapaxes(0, 1))
    with IterativeReconstructor(
        projection_geometry=scan,
        volume_geometry=grid,
        detector_padding=2,
        output_shape=(10, 24, 24),
    ) as rec:
        result = rec.align(
            supplied,
            input_axes=["angles", "detY", "detX"],
            reconstruction_method=method,
            iterations=6,
            taper=False,
            upsample_factor=20,
            max_shift=1.0,
            solver_options={"filter_type": "SINC", "cutoff_freq": 0.35},
            recon_mask_radius=None,
        )
        with DirectReconstructor(
            projection_geometry=result.geometry,
            volume_geometry=grid,
            detector_padding=2,
        ) as direct:
            expected = direct.FBP(
                measured, recon_mask_radius=None, clear_gpu_cache=True
            )
            cp.maximum(expected, 0, out=expected)
        expected = rec._finish_reconstruction(expected, recon_mask_radius=None)
    assert result.state is None
    assert result.image.shape == (10, 24, 24)
    assert bool(cp.isfinite(result.image).all())
    assert result.residuals[-1] < result.residuals[0]
    np.testing.assert_allclose(
        cp.asnumpy(result.image), cp.asnumpy(expected), rtol=1e-5, atol=1e-6
    )
    np.testing.assert_array_equal(cp.asnumpy(measured), cp.asnumpy(before))
