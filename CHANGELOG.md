# Change Log

## Unreleased

- Add FBP alignment through ``reconstruction_method="FBP"`` or
  ``"FBP3d_tomobar"``, alongside the iterative solvers. Reconstruct once per
  geometry, expose filter controls, preserve padding/cropping and failure cleanup,
  and return no iterative solver state for this direct method.

## v.2026.4.0.0

- Require ASTRA Toolbox 2.5 or newer and replace legacy GPULink integration
  with DLPack-compatible array handling.
- Refactor the public API around `DirectReconstructor`, `IterativeReconstructor`
  and `ProjectionOperator`, with explicit acquisition and volume geometries.
  Remove former reconstruction classes, historical import aliases and `tomobar.supp`;
  existing scripts must migrate to the documented public modules.
- Add a selectable Fourier-based USFFT projection backend alongside ASTRA,
  and extend geometry support and examples for tomography and laminography.
- Reorganise reconstruction, projectors, solvers, regularisers and CUDA kernel
  loading into dedicated modules; expose `SolverState` from
  `tomobar.reconstruction.state` and keep package metadata imports CPU-safe.
- Standardise the iterative reconstruction subset option as `num_subsets`.
  ADMM now uses the full dataset, removing experimental subset-based variants;
  FISTA and OSEM retain subset support.
- Use 64-bit indexing in ROF-TV, PD-TV, SB-TV, FGP-TV, TGV and nonlinear
  diffusion CUDA kernels to avoid index overflow on large volumes.
- Propagate failed 3D ASTRA projections as exceptions through checked composite
  calls, preventing failed backprojections from silently returning zero volumes.
  Release temporary data links after each operation while reusing projector handles.
- Add optional 3D FBP GPU cache clearing, including before backprojection, to
  release unused CuPy allocations and FFT plans when memory is limited.
- Improve CPU-safe preprocessing imports, load dynamic flat-field dependencies
  only when needed, and fix dynamic normalisation option handling.
- Refresh documentation, migration guidance, demos and geometry visualisations;
  expand regression coverage for geometry, subsets, resource cleanup, failure
  propagation and large-volume kernel indexing.
- Update CI and Conda publishing setup, add workflow validation, and make
  documentation builds independent of a preinstalled Conda environment.

## v.2026.3.1.0

Stripe Weighted Least Squares (SWLS) [method](http://ieeexplore.ieee.org/document/7967846/) added to the list of data fidelities. Demo with dendrites (RealData.py) demonstrates the benefit of using such method.

## v.2026.3.0.0

We apologise for the abrupt change, but starting from this version, iterative reconstruction methods will no longer be accessible through the `RecToolsIR` class. Only `RecToolsIRCuPy` will be supported going forward.

The primary reason for this decision is our intention to remove the dependency on the Regularisation Toolkit. Our goal is to move toward a fully CuPy-based solution that does not rely on pre-built external libraries, is quick to install, and remains effectively OS-agnostic. Maintaining compatibility with the pre-built Regularisation Toolkit, while simultaneously supporting two reconstruction classes — `RecToolsIR` (dependent on it) and `RecToolsIRCuPy` (independent of it) — has become increasingly time-consuming and difficult to justify. Especially as the software being in production where only methods from `RecToolsIRCuPy` are in use.

Moreover, the practical benefit of continuing to maintain `RecToolsIR` is limited, as the corresponding methods implemented in `RecToolsIRCuPy are significantly faster and more efficient.

We are actively developing `RecToolsIRCuPy, and further improvements are ongoing. Please note that additional breaking changes may occur in future releases as development progresses.

We appreciate your understanding and patience during this transition. The access to `RecToolsIR` still possible from older versions.

Changes:
* `RecToolsIR` class and all associated tests were removed. The old demos are still available in `methods_IR_legacy`.
* Dependency on [Regularisation Toolkit](https://github.com/TomographicImaging/CCPi-Regularisation-Toolk) is dropped.
* Significant refactoring of the `RecToolsIRCuPy` class.
* Breaking change that removes `datafidelity` from the class and one can control data fidelities from the `_data_` dictionary given as `_data_["data_fidelity"]`.
* `num_subsets` added to `RecToolsIRCuPy` class as it is a geometry related parameter.
* Ordered Subsets Expectation Maximization (OSEM) and MLEM added in `RecToolsIRCuPy` for emission-type data.
* Upgrade of dependencies to CuPy 14.* and numpy 2.4.


## v.2026.2.0.0

The ADMM implementation has been replaced with a new linearised variant that avoids the use of SciPy linear algebra solvers and instead relies directly on gradient-descent–type iterations. With appropriate parameter selection, this approach converges quickly and exhibits improved numerical stability.

Rewriting ADMM in this linearised form also enabled further acceleration through the use of CuPy and ordered subsets. When warm-started with an FBP reconstruction and combined with ADMM-OS and regularisation, the reconstruction can be performed very efficiently, often requiring only a few iterations (e.g., the reconstruction bellow is done with 24 subsets and 2 iterations of the method).

<div align="center">
  <img src="docs/source/_static/ADMM_rec_cupy.png" width="1000">
</div>

## v.2026.1.0.0

To better communicate breaking changes, ToMoBAR is moving from calendar versioning to semantic versioning (mixed). The initial `2026.1.0.0` release is based on the `2025.12` version.

## v.2025.10

### Changed
`DetectorsDimH_pad` parameter works now in CuPy iterative methods available in `RecToolsIRCuPy` class.
This allows reconstructing without artifacts on the edges of the reconstruction grid. Especially useful for
reconstructing data that is larger than the field of view.

### Fixed
SIRT CuPy algorithm has been fixed.

### New
FISTA iterative method in `RecToolsIRCuPy` dropped its dependency on Regularisation Toolkit. Currently two regularisers
available to use: `PD_TV` and `ROF_TV` and they were accelerated and optimised. Therefore, FISTA with CuPy is up to 3 times faster compared
to the previous version and potentially a magnitude faster compared to FISTA in `RecToolsIR`.

## v.2025.08

### Changed
- $\sf\color{red}Breaking$ $\sf\color{red}changes!$ The API for initializing geometry in both direct and iterative methods (the `RecTools` class) has been updated. A new parameter, `DetectorsDimH_pad`, has been [introduced](https://dkazanc.github.io/ToMoBAR/api/tomobar.methodsDIR.html) to control edge padding along the detector's horizontal dimension. This parameter can help reduce circular/arc [artifacts](https://dkazanc.github.io/ToMoBAR/tutorials/real_data_recon.html) in reconstructions, such as saturated circles or arcs. See updated [Tutorials](https://dkazanc.github.io/ToMoBAR/tutorials/direct_recon.html) and [Demos](https://github.com/dkazanc/ToMoBAR/tree/master/demos/Python).
- Log-Polar method (`FOURIER_INV` in `RecToolsDIRCuPy`) has been further accelerated and it is significantly faster FBP.

