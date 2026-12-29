# Adaptive Diffusion Threshold

Question-conditioned confidence threshold selection for frozen Nemotron-Labs-Diffusion-3B.

## Method

A lightweight predictor uses hidden states from the causal prompt prefill to select one confidence threshold from {0.6, 0.7, 0.8, 0.9} per question. The selected threshold remains fixed throughout generation, while native adaptive token commitment is retained. The backbone is frozen.

## Experiments

GSM8K and SVAMP each contribute 300 questions (180 train, 60 validation, 60 test). All four thresholds are evaluated for each question, yielding 2,400 rollouts. Predictors are trained jointly across benchmarks.

| Policy | Test accuracy (%) | Estimated TFLOPs / question |
| --- | ---: | ---: |
| Fixed 0.6 | 87.50 | 12.44 |
| Fixed 0.7 | 86.67 | 14.68 |
| Fixed 0.8 | 92.50 | 16.67 |
| Native 0.9 | 92.50 | 19.85 |
| V1 | 89.17 | 13.53 |
| V2 | 88.33 | 12.56 |
| V3 | 90.83 | 13.61 |

V3 reduces estimated backbone FLOPs by 31.44% relative to the native threshold, with a 1.67 percentage-point accuracy decrease. These are offline policy-replay results, not measured end-to-end speedups. Predictor overhead is not included in the FLOP estimates. Test results were inspected during exploratory development; the reported comparisons are exploratory.

## Repository layout

- `src/`: preparation, generation, evaluation, predictor training, ablation, search and statistical analysis.
- `notebooks/run.ipynb`: experiment execution.
- `data/`, `results/`: public outcome tables and aggregate results.

## Local execution

Use Python 3.12 and a CUDA-capable PyTorch environment. Install dependencies with `pip install -r requirements.txt` (use a PyTorch build compatible with your CUDA environment).

Place the original model under `models/Nemotron-Labs-Diffusion-3B/`, the sample manifest at `data/samples.json`, and local credentials in `apikey.txt` (`OPENROUTER_API_KEY`, and `HF_TOKEN` for preparation). Run `notebooks/run.ipynb` from the project root or notebook directory. Preparation requires the original seed manifests and currently uses AutoDL-oriented cache defaults. Search reruns use a separate directory.

The public repository excludes raw questions, generations, hidden states, credentials and model weights. Full rollout reproduction requires these local inputs; the public tables support inspection of the reported results.
