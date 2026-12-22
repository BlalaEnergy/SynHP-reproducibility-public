# Software validation

The public source package was checked on 2026-12-22 with Python 3.10.18, PyTorch 2.5.1 and the dependencies recorded in `requirements-tested.txt`.

- Seven unit tests passed. Two tests of the anatomical networks are skipped until the compatible external model modules have been supplied.
- The six-command synthetic workflow passed, including the unit tests, generated image and manifest checks, template generation, HSV extraction and random forest regression.
- All 23 Python files and 16 JSON configuration files parsed successfully.
- An included Efficient-KAN model completed a synthetic forward and backward pass. The integration adapter also correctly reported missing anatomical model files.

Scikit-learn reported K-means convergence warnings for duplicated synthetic masks and a Windows MKL threading warning. Both template generation and the full public software check completed successfully.

These checks validate software operation with synthetic data. Clinical performance and the complete anatomical workflow require the original restricted clinical data, compatible model implementations and historical experiment settings.
