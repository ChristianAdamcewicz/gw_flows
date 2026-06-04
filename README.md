A companion repository for [Adamcewicz et al. (2026)](https://dcc.ligo.org/P2600300), with code to train and sample normalizing flow models for gravitational-wave posteriors, then reweight the resulting samples.

This repository contains:

- `train_sample.py` - for training and sampling from a normalizing flow model for a gravitational-wave posterior.
- `reweight.py` - for reweighting samples from the normalizing flow model to follow the target posterior.
- `flowjax_functions.py` - helper functions for building and training normalizing flow models in `flowjax`.
- `collect_nested_samples.py` - for collecting nested samples from dynesty files in a bilby directory.
- `train_sample_reweight.sh` - a bash script to help collected nested data, train and sample a normalizing flow model, then reweight the samples given a single bilby directory and a directory for outputs.

To add:

- `gw_flow_env.yaml` - environment used for the above scripts.
- `iterative_train_sample.py` - for iteratively training and sampling from a normalizing flow model for a gravitational-wave posterior.
- `iterative_train_sample_reweight.sh` - a bash script to help train and sample a normalizing flow model, then reweight the samples, then feed these back into training for several iterations.
