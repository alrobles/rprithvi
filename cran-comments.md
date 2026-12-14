## Test environments

* Local Linux x86_64 workstation (R 4.3.3, CPU + NVIDIA RTX 2000 Ada CUDA)
* GitHub Actions (`ubuntu-latest` with and without LibTorch C++ binaries, `macos-latest`, `windows-latest`)

## R CMD check results

0 errors | 0 warnings | 1 note

* This is a new release (`Version: 0.2.0`).
* All examples, vignettes, and unit tests guard `LibTorch` execution with
  `torch::torch_is_installed()` and complete offline in ~15 seconds using a
  compact synthetic encoder (`prithvi_synthetic_encoder()`), never writing
  outside `tempdir()` during checks or
  `tools::R_user_dir("rprithvi", which = "cache")` when explicitly requested by
  the user.
