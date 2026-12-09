Align projections by reprojection
=================================

With an open iterative reconstructor ``rec`` from :doc:`iterative_reconstruction`,
alternate reconstruction and translation registration::

    result = rec.align(
        projections,
        reconstruction_method="SIRT",
        iterations=20,
        reconstruction_iterations=1,
        max_shift=5.0,
        registration_sigma=[2.0] * 5 + [1.0] * 5 + [0.0],
    )
    image = result.image
    shifts = result.shifts  # (views, 2): horizontal, vertical, in pixels

On success, ``rec`` retains the corrected geometry. The measured projections
are unchanged: alignment updates detector shifts rather than resampling data.
On failure, the starting geometry is restored.

Use ``solver_options`` to configure the inner method, for example
``solver_options={"nonnegativity": True}``. For regularised alignment, pass
``regularisation=Regularisation(method="PD_TV", strength=0.001)`` after importing
:class:`~tomobar.options.Regularisation`.

Filtered backprojection
-----------------------

Select ``reconstruction_method="FBP"`` (or ``"FBP3d_tomobar"``) to reconstruct
with full-view 3D FBP instead of an iterative solver::

    result = rec.align(
        projections,
        reconstruction_method="FBP3d_tomobar",
        iterations=20,
        reconstruction_iterations=1,
        solver_options={"filter_type": "SINC", "cutoff_freq": 0.35},
        max_shift=5.0,
    )

Use a reconstructor with ``num_subsets=1``. FBP performs one reconstruction per
alignment cycle and one after the final geometry update; keep
``reconstruction_iterations=1`` and ``final_reconstruction_iterations=None``
or ``1``. It does not use a warm start, regularisation, weights or iterative
solver controls. Invalid combinations raise an error before geometry updates.

For FBP, ``solver_options`` accepts ``filter_type``, ``cutoff_freq``,
``clear_gpu_cache`` and ``nonnegativity``. Cache clearing and nonnegativity
default to True; nonnegativity clips the full-grid FBP image before reprojection.
Registration uses unmasked full-grid images; the requested mask and output crop
apply only to the returned image. The final result has ``state=None`` because
there is no iterative continuation state. Geometry rollback, registration and
convergence diagnostics follow the same rules as the iterative methods.

Registration and stopping
-------------------------

``registration_sigma`` optionally smooths both images with a Gaussian before
centring and tapering for registration. Widths are in detector pixels. The default
0 disables filtering; a scalar gives a fixed width, and a sequence supplies one
width per cycle with its last value held thereafter. Its length must not exceed
``iterations``. Reconstruction always uses the original measurements. Start with
smoothing to suppress noisy high-frequency structure, then reduce the width to
refine alignment. This filtering works with either registration backend.

Inspect ``result.convergence`` for RMS applied shift updates,
``result.estimated_convergence`` for RMS reference-fixed corrections before
relaxation/limiting, and ``result.residuals`` for unfiltered reprojection error.
Stopping uses the estimated corrections, so small relaxation or ``max_shift``
cannot manufacture convergence. All views must be usable, the final scheduled
filter width must have been reached, and the correction must be at most
``tolerance`` for ``convergence_patience`` consecutive stable cycles (default 3).
Residual stability means ``abs(new - old) <= residual_tolerance *
max(abs(old), 1e-12)``, with ``residual_tolerance=1e-3`` by default. The first
cycle cannot establish stability; a failing cycle resets the count. Convergence
is checked again after the final reconstruction and can be revoked. Histories
contain the alignment cycles; the residual history additionally includes the
final reconstruction. Small corrections do not establish absolute accuracy.
The default reference preserves the mean starting shift; ``reference_view=i``
fixes one view instead. Only translations are estimated, and laminography
recovery has not been validated by the synthetic tomography tests.

See :meth:`~tomobar.reconstruction.iterative.IterativeReconstructor.align` for
registration controls and result fields. The implementation follows the
reconstruction/reprojection approach of Gürsoy et al. [GURSOY2017]_. Run ``demos/alignment/synthetic_alignment.py``
for a comparison with known shifts.

Low-pass registration is motivated by Sanders, *Phase Based Alignment and
Improved Projection Matching of Parallel Beam Tomography Data* (2018),
https://arxiv.org/abs/1803.04495. Filter schedules are optional tuning controls,
not a guarantee of faster convergence on every dataset.
