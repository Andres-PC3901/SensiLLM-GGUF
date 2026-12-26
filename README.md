# SensiLLM-GGUF: sensitivity-aware GGUF quantization

![Status](https://img.shields.io/badge/Status-Experimental-orange)

**SensiLLM-GGUF** chooses the GGUF type of every matrix of a language model from how much its quantization error would change the model's predictions, using the importance score of [SensiLLM](#relation-to-sensillm). The output is a normal GGUF file that llama.cpp and Ollama load without changes.

On Qwen3.5-27B and Qwen3.8-27B it reached the quality of llama.cpp's Q4_K_M (with an importance matrix) in a file **5 % smaller**.

**Quantized model:** [Qwen3.8-27B-SensiLLM-GGUF on Hugging Face](https://huggingface.co/wecvte/Qwen3.8-27B-SensiLLM-GGUF).

It has **not** yet been compared on those models against llama.cpp's automatic per-tensor mode (`--target-size`), and on a small model that mode tied with this method. See [Limitations](#limitations).

## Method

For every weight, the damage of a quantization error is estimated as

$$
D_{ij}=(\Delta W_{ij}\cdot A_j\cdot G_i)^2
$$

- $\Delta W_{ij}$: quantized weight minus original weight.
- $A_j$: root mean square (RMS) activation of input channel $j$.
- $G_i$: estimated sensitivity of output channel $i$ (diagonal Fisher approximation, with targets sampled from the model's own predictions).

For each matrix the total damage and the size are measured for `IQ3_S`, `IQ4_XS`, `Q4_K`, `Q5_K` and `Q6_K`. A Lagrangian search then picks one type per matrix with the least total damage within the size budget, and `llama-quantize` writes the file.

No training is involved and no weight is updated by gradients: they are only used to measure sensitivity.

## Results

Agreement is the share of positions where the compressed model predicts the same next token as the uncompressed (bf16) model, on 1280 sequences of 128 tokens not used for calibration. Lower perplexity is better.

### Qwen3.8-27B (RTX 3060, 12 GB)

| Model | Size (GB) | Agreement | Perplexity |
|---|---:|---:|---:|
| Uncompressed (bf16) | 54.66 | 100 % | 11.35 |
| **SensiLLM-GGUF, 95 %** | **16.16** | **94.9 %** | 11.41 |
| Ollama `qwen3.8:27b-q4_K_M` | 16.81 | 93.2 % | 11.48 |
| llama.cpp Q4_K_M with imatrix | 17.01 | 94.7 % | 11.41 |

Memory measured in Ollama (4096 context, text only): 16.56 GB against 17.23 GB for Ollama's file. Neither fits entirely on a 12 GB GPU.

### Qwen3.5-27B (A100)

| Model | Size (GB) | Agreement (same / other texts) |
|---|---:|---:|
| llama.cpp Q4_K_M with imatrix | 17.01 | 95.13 / 95.33 % |
| **SensiLLM-GGUF, 95 %** | **16.16** | **95.60 / 95.86 %** |
| SensiLLM-GGUF, 90 % | 15.30 | 94.69 / 94.87 % |

GPU memory: 15672 MiB at 95 % against 16482 MiB for Q4_K_M.

### Small models: the advantage does not show

Qwen2.5-1.5B, with an earlier version of this program, against llama.cpp's automatic mode (`--target-size`, measured scoring):

| Size | SensiLLM-GGUF | llama.cpp automatic |
|---|---:|---:|
| 95 % | 90.66 / 88.84 % | 90.66 / 89.03 % |
| 100 % | 91.59 / 89.85 % | 91.65 / 91.59 % |

Qwen2.5-0.5B, with this program: 87.9 % at 95 % of the size, against 90.1 % for Q4_K_M. Only 24 of its matrices accept these GGUF types (row width must divide by 256), so there is little to choose from.

## Limitations

- On the 27B models it has not been compared against llama.cpp's automatic per-tensor mode. Until then, do not read these results as "better than llama.cpp".
- The saving is modest (5 % of the file), not a change of hardware class.
- Calibration and most test sequences come from different positions of the same texts. This can favor the methods calibrated here over files calibrated elsewhere, such as Ollama's.
- Agreement and perplexity measure how close the model stays to the original. They do not measure reasoning, coding or instruction following.
- Only bfloat16 checkpoints are supported. Tested with Qwen2.5 and Qwen3.5/3.8.
- The 27B results were produced with the research scripts this program was extracted from. For Qwen3.8-27B this program selects the same matrices and, from the same measurements, the same types; the full 27B run has not been repeated with it.
- Tested on Windows only.

## Requirements

- NVIDIA GPU with CUDA.
- Python 3.13, Git, CMake, Visual Studio 2022 (C++) and the CUDA Toolkit.
- For a 27B model: 12 GB of GPU memory, 64 GB of RAM and about 200 GB of free disk.

## Installation

```bat
install.bat
```

It creates `.venv` from `requirements.txt` (about 3 GB of downloads) and runs `build_llama.bat`, which downloads llama.cpp at the tested commit, builds it with CUDA and compiles the evaluator (`eval.cpp`).

## Usage

1. Put a few plain-text (UTF-8) files of at least 100,000 characters in `texts/`. They are used for calibration and testing. **No texts are distributed with this repository**, so your numbers will differ from the ones above.
2. Optionally, put different texts in `test_texts/` to also measure on material never used to calibrate.
3. Run:

```bat
SensiLLM-GGUF.bat --model Qwen/Qwen3.8-27B --size 95 --evaluate
```

| Argument | Description | Default |
|---|---|---|
| `--model` | Hugging Face model ID or local folder | required |
| `--size` | Size as % of Q4_K_M with imatrix | 95 |
| `--llama` | Folder of an already built llama.cpp | `llama.cpp/` |
| `--work` | Folder for the large files | `models/` |
| `--gpu-layers` | Layers llama.cpp puts on the GPU | what fits |
| `--evaluate` | Measure quality after quantizing | off |
| `--compare NAME=FILE.gguf` | Other files to evaluate with the same test | none |

Every stage is saved in the work folder. If a run stops, run the same command again. Delete the work folder to start over, for example after changing the texts.

On Qwen3.8-27B with an RTX 3060, quantizing took about 2.5 hours and evaluating four files about 5.5 hours. Layers are moved to the GPU one at a time to measure sensitivity, so the model does not need to fit on it.

To use the result in Ollama, create a `Modelfile` with `FROM path/to/sens95.gguf` (plus the `RENDERER` and `PARSER` lines of the original model) and run `ollama create my-model -f Modelfile`.

## Project structure

```text
.
├── sensillm_gguf.py
├── eval.cpp             (perplexity and agreement evaluator)
├── SensiLLM-GGUF.bat
├── install.bat
├── build_llama.bat
├── requirements.txt
├── texts/               (add your own .txt files)
├── models/              (large files, not versioned)
├── results/             (one JSON per model, not versioned)
├── LICENSE
└── README.md
```

## Relation to SensiLLM

SensiLLM uses the score $S_{ij}=|W_{ij}|\cdot A_j\cdot G_i$ to set the least important weights to zero. That does not make files or memory smaller. This project uses the same activity and sensitivity measurements to decide the precision of each matrix, which does.

## Roadmap

- [ ] Compare on Qwen3.8-27B against llama.cpp's automatic per-tensor mode (`--target-size`).
- [ ] Downstream benchmarks (code, reasoning).
- [ ] Test calibration and evaluation on fully independent corpora.
- [ ] More model families.
- [ ] Linux build script.

## Author

**Juan Andres Gutierrez Martinez**

## License

Code is released under the MIT License (see `LICENSE`). llama.cpp is downloaded separately and keeps its own license.
