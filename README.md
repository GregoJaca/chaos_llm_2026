studying LLMs with the tools on non-linear dynamics and chaos theory.

# Chaos LLM Experiment

This project generates equidistant perturbations in prompt embedding space, runs greedy decoding with optional adaptive early stop, and saves token-id outputs for downstream analysis.

## Setup

Create a virtual environment and install dependencies:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Linux/HPC:

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Edit config.yaml. All parameters are configurable there, including:
- model path
- perturbation magnitudes
- sliding window sizes
- max generation length
- adaptive stop

## Prompt file format

prompts.txt uses one prompt per line. You can optionally name a prompt by prefixing with a name and a tab:

```
my_prompt_name<TAB>This is the prompt text.
```

If no name is provided, a name like prompt_0 is assigned.

## Run

From the repo root:

```
python run_experiment.py --config config.yaml
```

Linux:

```
python run_experiment.py --config config.yaml
```

If output.save_text is true, each run also writes a JSON file (see output.text_filename)
with baseline and perturbed decoded text.

If logits.enabled is true, each run also writes logits metrics (see logits.filename).

Each run creates a folder named:

```
run_{sliding_window}_{perturbation}_{prompt_name}_seed_{seed}
```

Inside each run folder:
- config.json: snapshot of the parameters used
- tokens.npz: baseline and perturbed token id sequences

tokens.npz contains:
- baseline_ids: 1D int array (prompt + generated tokens if enabled)
- perturbed_ids: 2D int array with padding
- perturbed_lengths: 1D int array of true lengths
- divergence_index: 1D int array, -1 if no divergence before stop
- prompt_len: scalar int

## Serving the looped report

The looped report delivery links (e.g. `http://<tailnet-ip>:8898/looped_report.pdf`)
are served from the `looped_report/` directory on port 8898:

```
python scripts/serve_looped_report.py
```

The script binds 0.0.0.0:8898 (override with `--port N` or the `LOOPED_REPORT_PORT`
environment variable), so it is reachable through the machine's Tailscale IP.
If the port is already taken it exits without disturbing the running instance.

## Notes

- Equidistant perturbations are constructed as a regular simplex in a subspace. This requires num_conditions <= subspace_dim.
- Adaptive stop compares each generated token to the baseline and stops at the first mismatch.

## Analysis

Edit analysis.yaml, then run:

```
python run_analysis.py --config analysis.yaml
```

Agreement curves and logit divergence curves are controlled in analysis.yaml.

## Inspect tokens

Print token ids (and optionally token strings) from a run folder:

```
python print_tokens.py --run-dir run_4096_0.0004_interstellar_travel_seed_42 --max-tokens 80 --config config.yaml
```

## Export text without re-running

Decode an existing tokens.npz into a text JSON file:

```
python export_text.py --run-dir run_4096_0.0004_interstellar_travel_seed_42 --config config.yaml
```

With token string decoding:

```
python print_tokens.py --run-dir run_4096_0.0004_interstellar_travel_seed_42 --decode --config config.yaml
```

## Tests

Run the unit tests:

```
python -m unittest tests.test_divergence
python -m unittest tests.test_analysis_e2e
python -m unittest tests.test_agreement
```

## Environment

If you use VS Code, the repo includes a .env file that sets PYTHONPATH=src.
The wrapper scripts above also handle PYTHONPATH automatically.

## Data

Large experiment outputs are intentionally not committed. `results/`, `results_big/`,
`_tmp/` and the generated notebook/plot folders are git-ignored and can be recreated
with the scripts in `scripts/` and `analysis_*/`.

To reclaim disk space on a laptop without touching the code or tracked figures:

```
git clean -fdX -- results results_big results_big_small _tmp analysis_loop_fit
```

`rp_selected_src/` is derived source data for the RP figures (also ignored); re-export
it from the run outputs with the `scripts/rp_*` scripts before regenerating those figures.
