# WavePrune on BabyLM

Read the [preliminary report](MIDTERM_REPORT.md), [held-out comparison](results/figures/summary_table.md) and [run manifest](results/run.json). The report is maintained separately. Training never edits it.

## Reproduce the experiment

From the repository root in PowerShell, using Python 3.10, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_midterm.py --mode midterm --output .local/reproduction
.\.venv\Scripts\python.exe verify.py --output .local/reproduction
.\.venv\Scripts\python.exe compare_context.py --output .local/reproduction
```

On Linux or macOS use `.venv/bin/python`. The program selects CUDA, MPS or CPU. The recorded experiment used CPU PyTorch 2.6.0 with six threads. Allow for timing and numerical variation on different systems.

The final command separately reproduces the matched-context diagnostic in `figures/matched_suffix.csv`. Repeat it after changing checkpoints or data. It evaluates RoPE and WavePrune on the final quarter of each long block.

## Inspect the submitted run

```powershell
.\.venv\Scripts\python.exe verify.py --artifacts-only
.\.venv\Scripts\python.exe src/download_data.py
.\.venv\Scripts\python.exe verify.py
```

The first command checks the WavePrune equation against an independent implementation, source totals, tokenizer, logs, metrics, tables and PNG integrity. The last two commands fetch missing inputs and verify source hashes, causal prefixes, checkpoint selection and held-out scores. The project ZIP includes checkpoints. A Git checkout omits them, so use the reproduction commands above to create a fresh run.

## Run modes

| Setting | Fast | Midterm | Full |
|---|---:|---:|---:|
| Default output | `results/fast` | `results` | `results/full` |
| Training BPE cap | 32,000 | 1,500,000 | 1,500,000 |
| BPE vocabulary | 512 | 2,048 | 8,192 |
| Steps per model | 200 | 1,600 | 1,000 |
| Layers / heads / width | 2 / 3 / 48 | 3 / 3 / 96 | 4 / 4 / 256 |
| Batch size | 4 | 8 | 32 |
| Evaluation lengths | 32, 64, 128 | 128, 256, 512 | 128, 256, 512 |
| Targets per development partition | 2,560 | 40,960 | 40,960 |

```powershell
.\.venv\Scripts\python.exe run_midterm.py --mode fast
.\.venv\Scripts\python.exe verify.py --output results/fast
.\.venv\Scripts\python.exe run_midterm.py --mode midterm
.\.venv\Scripts\python.exe run_midterm.py --mode full --max_tokens 1500000
```

Each command writes to its designated output directory, replacing previous artifacts there. Use a fresh `--output` directory to preserve previous runs. Fast mode is for smoke testing. Full mode is a larger optional model. Settings are in [configs/default.yaml](configs/default.yaml). Each source's evaluation quota must be divisible by four times the training context.

## Data and sampling

The [Cambridge CLIMB mirror](https://huggingface.co/datasets/cambridge-climb/BabyLM) provides the English 2023 BabyLM Strict-Small corpus. The loader fetches 20 files from `clean/10M` and `clean/dev` at revision `cc97294c35939b99347da1c60090d7994de7076f`. For offline use, populate `data/10M` and `data/dev` using the paths in the run manifest. Raw corpora are excluded from the package. Consult the dataset card for source terms.

The BPE trainer uses training text only, with a preliminary word budget of `max_tokens / 10` per source, rounded up to the end of a line. Each model sees the same complete-line prefixes capped by BPE count per source, including EOS. Pass `--max_tokens 0` to use all training files. Random windows include their final target and never cross source boundaries. The validation and comparison streams use successive nonoverlapping portions of each development file. An EOS marker delimits lines within each stream. Document boundaries are not guaranteed.

## Reading the outputs

- `eda/` contains counts, line lengths and token frequencies.
- `logs/` records interval training loss, selection loss and perplexity, training throughput and elapsed time.
- `checkpoints/` contains the lowest selection-loss checkpoint for each model.
- `figures/` contains the loss plots, held-out comparison table, perplexity plot and unrounded metrics. The JSON fields `val_loss` and `val_ppl` here refer to the second development partition. The field `selection_loss` refers to the first.
- `run.json` records settings, input hashes, runtime and the add-one unigram baseline. `tokenizer.json` stores the shared tokenizer.

WavePrune follows [Du et al., equation 6](https://arxiv.org/html/2610.06963v1#S3.SS1). `waveprune_periods` sets the number of rotation periods per channel. The dense implementation measures the effect of masking. Its throughput includes cross-entropy and excludes the accuracy calculation.
