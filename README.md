# Adaptive Diffusion Threshold

Question-conditioned confidence threshold selection for frozen Nemotron-Labs-Diffusion-3B. GSM8K and SVAMP: 600 questions, 4 thresholds, 2,400 rollouts. Offline policy replay, not an integrated online speed benchmark.

V3: 90.83% accuracy, 13.61 estimated TFLOPs versus native 92.50%, 19.85 TFLOPs. FLOPs are analytical estimates. Test results were inspected during exploratory development.

## Local execution
Place model weights under `models/`, credentials in `apikey.txt`, and the original sample manifest in `data/samples.json`. Run `notebooks/run.ipynb`. The public repository excludes raw questions, generations, hidden states, credentials and model weights. Preparation requires the original seed manifests. Search reruns use a new directory to preserve original checkpoint identity.

Public aggregate results and anonymized outcome tables are under `results/` and `data/`.
