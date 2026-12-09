"""Translation alignment by alternating reconstruction and reprojection.

Algorithmic references (independent implementation, no TomoPy dependency):
Gürsoy et al. [GURSOY2017]_ and TomoPy align_seq/align_joint,
https://tomopy.readthedocs.io/en/latest/_modules/tomopy/prep/alignment.html.
Unlike their projection-warping implementation, shifts update the forward
model here; the original measured projections are never repeatedly resampled.
"""

from dataclasses import dataclass, replace

import numpy as np

from tomobar._validation import _positive_integer, _real, _boolean

from tomobar._alignment_registration import (
    _constrain_updates,
    _estimate_updates,
    _registration_function,
    _registration_window,
    _relative_residual,
)


@dataclass(frozen=True)
class AlignmentResult:
    """Alignment output, with shifts in (horizontal, vertical) detector pixels.

    image is the requested masked/cropped output; state retains the full-grid
    image and prepared data for iterative continuation, or is None for FBP.
    shifts are absolute detector
    shifts, not image motion: the archive's synthetic motion has the opposite
    sign. shift_history includes the initial geometry. convergence contains
    RMS applied update magnitudes in pixels; residuals contains relative L2
    projection errors before each registration and after the final solve.
    estimated_convergence contains RMS reference-fixed corrections before damping
    or limiting. Convergence also requires stable residuals over consecutive cycles
    and verification after the final solve. valid_views records which projections
    supplied usable registration signals.
    """

    image: object
    shifts: np.ndarray
    shift_history: np.ndarray
    convergence: np.ndarray
    residuals: np.ndarray
    valid_views: np.ndarray
    converged: bool
    geometry: object
    state: object
    estimated_convergence: np.ndarray


def _registration_sigmas(value, iterations):
    """Validate a scalar or per-cycle sequence; hold the last width thereafter."""
    if np.ndim(value) == 0:
        return (_real(value, "registration_sigma", allow_zero=True),)
    if not isinstance(value, (list, tuple, np.ndarray)) or np.ndim(value) != 1:
        raise TypeError("registration_sigma must be a scalar or 1D sequence")
    if not 1 <= len(value) <= iterations:
        raise ValueError(
            "registration_sigma must have between 1 and iterations entries"
        )
    return tuple(_real(v, "registration_sigma", allow_zero=True) for v in value)


def _rms_update(updates, valid_views):
    return float(np.sqrt(np.mean(np.sum(updates[valid_views] ** 2, axis=1))))


def _residual_stable(previous, current, tolerance):
    return abs(current - previous) <= tolerance * max(abs(previous), 1e-12)


def _prepare_solver_options(solver_options):
    """Copy caller settings and keep alignment controls out of the inner solve."""
    if solver_options is None:
        options = {}
    elif not isinstance(solver_options, dict):
        raise TypeError("solver_options must be a dictionary or None")
    else:
        options = solver_options.copy()
    alignment_parameters = {"initial", "input_axes", "iterations", "recon_mask_radius"}
    if alignment_parameters.intersection(options):
        raise ValueError(
            "set initial/input_axes on align; iteration and mask settings have separate alignment parameters"
        )
    options.setdefault("nonnegativity", True)
    return options


def _prepare_fbp_options(
    reconstructor, options, initial, inner_iterations, final_iterations
):
    """Keep one-pass FBP controls separate from iterative solver settings."""
    if inner_iterations != 1 or final_iterations != 1:
        raise ValueError(
            "FBP performs one reconstruction per geometry; reconstruction_iterations "
            "and final_reconstruction_iterations must be 1 (or None for the final count)"
        )
    if initial is not None:
        raise ValueError("FBP alignment does not accept an initial volume")
    if reconstructor.num_subsets != 1:
        raise ValueError("FBP alignment requires num_subsets=1")
    options = options.copy()
    if options.pop("regularisation", None) is not None:
        raise ValueError("FBP alignment does not support regularisation")
    nonnegativity = options.pop("nonnegativity")
    _boolean(nonnegativity, "nonnegativity")
    unknown = set(options) - {"filter_type", "cutoff_freq", "clear_gpu_cache"}
    if unknown:
        raise TypeError(f"Unsupported FBP alignment options: {sorted(unknown)}")
    options.setdefault("clear_gpu_cache", True)
    return options, nonnegativity


def _make_fbp_reconstructor(reconstructor):
    from tomobar.reconstruction.direct import DirectReconstructor

    return DirectReconstructor(
        projection_geometry=reconstructor.projection_geometry,
        volume_geometry=reconstructor.volume_geometry,
        detector_padding=reconstructor.detector_padding,
        device_index=reconstructor.device_index,
    )


def align(
    reconstructor,
    projections,
    *,
    iterations=20,
    reconstruction_method="SIRT",
    reconstruction_iterations=1,
    final_reconstruction_iterations=None,
    initial=None,
    input_axes=None,
    solver_options=None,
    regularisation=None,
    upsample_factor=10,
    normalization=None,
    registration_backend="skimage",
    taper=True,
    registration_sigma=0.0,
    relaxation=1.0,
    max_shift=None,
    tolerance=0.05,
    convergence_patience=3,
    residual_tolerance=1e-3,
    reference_view=None,
    recon_mask_radius=1.0,
    xp,
) -> AlignmentResult:
    """Internal driver; see IterativeReconstructor.align for the public parameter contract."""
    reconstructor._ensure_open()
    if getattr(reconstructor, "backend", "astra") != "astra":
        raise ValueError(
            "Detector-shift alignment requires backend='astra'; Fourier projectors do not support detector shifts"
        )
    iterations = _positive_integer(iterations, "iterations")
    inner_iterations = _positive_integer(
        reconstruction_iterations, "reconstruction_iterations"
    )
    final_iterations = _positive_integer(
        (
            inner_iterations
            if final_reconstruction_iterations is None
            else final_reconstruction_iterations
        ),
        "final_reconstruction_iterations",
    )
    upsample_factor = _positive_integer(upsample_factor, "upsample_factor")
    _boolean(taper, "taper")
    sigmas = _registration_sigmas(registration_sigma, iterations)
    convergence_patience = _positive_integer(
        convergence_patience, "convergence_patience"
    )
    residual_tolerance = _real(
        residual_tolerance, "residual_tolerance", allow_zero=True
    )
    relaxation = _real(relaxation, "relaxation")
    if relaxation > 1:
        raise ValueError("relaxation must be in (0, 1]")
    tolerance = _real(tolerance, "tolerance", allow_zero=True)
    if max_shift is not None:
        max_shift = _real(max_shift, "max_shift")
    if recon_mask_radius is not None:
        _real(recon_mask_radius, "recon_mask_radius")
    if normalization not in (None, "phase"):
        raise ValueError('normalization must be None or "phase"')
    if reference_view is not None:
        if isinstance(reference_view, (bool, np.bool_)) or not isinstance(
            reference_view, (int, np.integer)
        ):
            raise TypeError("reference_view must be an integer or None")
        if not 0 <= reference_view < reconstructor.projection_geometry.view_count:
            raise ValueError("reference_view is out of range")
    if min(reconstructor.projection_geometry.detector_shape) < 3:
        raise ValueError("alignment requires at least three detector rows and columns")
    options = _prepare_solver_options(solver_options)
    if regularisation is not None:
        if "regularisation" in options:
            raise ValueError(
                "specify regularisation directly or in solver_options, not both"
            )
        options["regularisation"] = regularisation
    use_fbp = reconstruction_method in ("FBP", "FBP3d_tomobar")
    if use_fbp:
        fbp_options, nonnegativity = _prepare_fbp_options(
            reconstructor, options, initial, inner_iterations, final_iterations
        )
    register = _registration_function(registration_backend, xp)
    start_geometry = reconstructor.projection_geometry
    # Prepare and own data only once, including any weights for the inner solver.
    if use_fbp:
        state = None
        prepared, _ = reconstructor._prepare_inputs(projections, input_axes=input_axes)
    else:
        state = reconstructor.initialise_solver(
            reconstruction_method,
            projections,
            initial=initial,
            input_axes=input_axes,
            **options,
        )
        prepared = state.projections
    measured = reconstructor._crop_projection(prepared)
    if not bool(xp.all(xp.isfinite(measured))):
        raise ValueError("projections must contain only finite values")
    window = (
        _registration_window(reconstructor.projection_geometry.detector_shape, xp)
        if taper
        else None
    )
    shift_history = [start_geometry.detector_shifts.copy()]
    convergence = []
    estimated_convergence = []
    stable_cycles = 0
    residuals = []
    valid_view_history = []
    converged = False
    direct = None

    def reconstruct(count):
        if not use_fbp:
            reconstructor.run(state, iterations=count)
            return state.image
        if direct.projection_geometry is not reconstructor.projection_geometry:
            direct.replace_geometry(reconstructor.projection_geometry)
        volume = direct.FBP(measured, recon_mask_radius=None, **fbp_options)
        if nonnegativity:
            xp.maximum(volume, 0, out=volume)
        return volume

    def check_finite(array, stage):
        if not bool(xp.all(xp.isfinite(array))):
            raise ValueError(
                f"{reconstruction_method} produced a nonfinite {stage}. "
                "Registration cannot proceed; check solver stability, input "
                "intensities and geometry. For OSEM, try fewer subsets and "
                "reconstruction_iterations=1."
            )

    try:
        if use_fbp:
            direct = _make_fbp_reconstructor(reconstructor)
        for cycle in range(iterations):
            # Reconstruct on the current geometry and predict measured views.
            volume = reconstruct(inner_iterations)
            check_finite(volume, f"reconstruction at alignment cycle {cycle + 1}")
            predicted = reconstructor.forward(volume)
            check_finite(predicted, f"reprojection at alignment cycle {cycle + 1}")
            residuals.append(_relative_residual(predicted, measured, xp))
            # Estimate residual translations, then choose a reference and step.
            updates, valid_views = _estimate_updates(
                predicted,
                measured,
                register=register,
                xp=xp,
                upsample_factor=upsample_factor,
                normalization=normalization,
                window=window,
                sigma=sigmas[min(cycle, len(sigmas) - 1)],
            )
            del volume, predicted
            # Fix the translation reference before measuring the requested correction.
            # Damping and clipping must never manufacture apparent convergence.
            estimated = _constrain_updates(
                updates,
                valid_views,
                reference_view=reference_view,
                relaxation=1.0,
                max_shift=None,
            )
            estimated_rms = _rms_update(estimated, valid_views)
            estimated_convergence.append(estimated_rms)
            updates = _constrain_updates(
                updates,
                valid_views,
                reference_view=reference_view,
                relaxation=relaxation,
                max_shift=max_shift,
            )
            update_rms = _rms_update(updates, valid_views)
            convergence.append(update_rms)
            valid_view_history.append(valid_views)
            # Move the forward model, keeping the measured data unchanged.
            updated_shifts = reconstructor.projection_geometry.detector_shifts + updates
            if np.any(updates != 0):
                reconstructor.replace_geometry(
                    replace(
                        reconstructor.projection_geometry,
                        detector_shifts=updated_shifts,
                    )
                )
            shift_history.append(updated_shifts.copy())
            stable = (
                valid_views.all()
                and estimated_rms <= tolerance
                and cycle >= len(sigmas) - 1
                and len(residuals) > 1
                and _residual_stable(residuals[-2], residuals[-1], residual_tolerance)
            )
            stable_cycles = stable_cycles + 1 if stable else 0
            if stable_cycles >= convergence_patience:
                converged = True
                break
        # Ensure the returned image/state correspond to the final shifts, not
        # the geometry from immediately before the last registration step.
        volume = reconstruct(final_iterations)
        check_finite(volume, "reconstruction after the final solve")
        predicted = reconstructor.forward(volume)
        check_finite(predicted, "reprojection after the final solve")
        residuals.append(_relative_residual(predicted, measured, xp))
        if converged:
            # The final reconstruction can change the registration target again.
            final_updates, final_valid = _estimate_updates(
                predicted,
                measured,
                register=register,
                xp=xp,
                upsample_factor=upsample_factor,
                normalization=normalization,
                window=window,
                sigma=sigmas[-1],
            )
            final_updates = _constrain_updates(
                final_updates,
                final_valid,
                reference_view=reference_view,
                relaxation=1.0,
                max_shift=None,
            )
            converged = bool(
                final_valid.all()
                and _rms_update(final_updates, final_valid) <= tolerance
                and _residual_stable(residuals[-2], residuals[-1], residual_tolerance)
            )
        image = (
            reconstructor._finish_reconstruction(
                volume.copy(), recon_mask_radius=recon_mask_radius
            )
            if use_fbp
            else reconstructor.solver_image(state, recon_mask_radius=recon_mask_radius)
        )
    except Exception:
        if reconstructor.projection_geometry is not start_geometry:
            reconstructor.replace_geometry(start_geometry)
        raise
    finally:
        if direct is not None:
            direct.close()
    return AlignmentResult(
        image=image,
        shifts=reconstructor.projection_geometry.detector_shifts.copy(),
        shift_history=np.asarray(shift_history),
        convergence=np.asarray(convergence),
        estimated_convergence=np.asarray(estimated_convergence),
        residuals=np.asarray(residuals),
        valid_views=np.asarray(valid_view_history),
        converged=converged,
        geometry=reconstructor.projection_geometry,
        state=state,
    )
