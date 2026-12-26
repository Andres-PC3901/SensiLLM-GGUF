"""SensiLLM-GGUF: choose the GGUF type of every matrix from how much its error would change the model's answers.

Damage of a weight error:  (error x activity of its input x sensitivity of its output)^2
For each matrix the damage of several GGUF types is measured, and the types are chosen to keep the total
damage as low as possible within a size budget. llama-quantize writes a normal GGUF file.

    python sensillm_gguf.py --model Qwen/Qwen2.5-0.5B --size 95 --evaluate

Every stage is saved in the work folder; if the run stops, run the same command again.
"""
import argparse
import gc
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")        # optional kernels that fail to build on Windows

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
TEXTS, TEST_TEXTS, RESULTS = HERE / "texts", HERE / "test_texts", HERE / "results"
CALIBRATION = [.06, .14, .18, .22, .34, .42, .51, .64]      # positions in each text, for the imatrix
SENSITIVITY = .06
TEST = [[.11, .27, .54, .73], [.39, .57, .70, .87], [.02, .32, .48, .80]]
TYPES = ["iq3_s", "iq4_xs", "q4_k", "q5_k", "q6_k"]
STEP = 4                                                    # type errors are measured on one row in STEP


# ------------------------------------------------------------------ tools
def binary(llama, name):
    exe = name + (".exe" if os.name == "nt" else "")
    for folder in (llama / "build" / "bin" / "Release", llama / "build" / "bin"):
        if (folder / exe).exists():
            return folder / exe
    raise SystemExit(f"{exe} not found under {llama / 'build'}. Build llama.cpp first (see README).")


def run(cmd, log, env=None):
    with open(log, "a", encoding="utf-8") as f:
        r = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT, env=env)
    if r.returncode:
        print("\n".join(Path(log).read_text(encoding="utf-8", errors="replace").splitlines()[-25:]))
        raise SystemExit(f"{Path(str(cmd[0])).name} failed, see {log}")


def read_gguf(llama, path):
    sys.path.insert(0, str(llama / "gguf-py"))
    from gguf import GGUFReader
    return {t.name: t for t in GGUFReader(path).tensors}


def free_gpu_gb():
    return torch.cuda.mem_get_info()[0] / 1e9


class Run:
    def __init__(self, args):
        self.model, self.llama = args.model, Path(args.llama).resolve()
        self.gpu_layers = args.gpu_layers
        self.name = Path(args.model).name
        self.dir = (Path(args.work) if args.work else HERE / "models") / self.name
        self.dir.mkdir(parents=True, exist_ok=True)
        RESULTS.mkdir(exist_ok=True)
        self.info_path = RESULTS / f"{self.name}.json"
        self.info = json.loads(self.info_path.read_text()) if self.info_path.exists() else {}

    def note(self, key, value):
        self.info[key] = value
        self.info_path.write_text(json.dumps(self.info, indent=1))
        print(f"  {key}: {value}", flush=True)

    def gguf(self, name):
        return self.dir / f"{name}.gguf"

    def snapshot(self):
        if Path(self.model).is_dir():
            return Path(self.model)
        from huggingface_hub import snapshot_download
        return Path(snapshot_download(self.model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja"]))

    def layers_on_gpu(self, path):
        """How many layers of a GGUF file fit on the GPU, leaving room to compute."""
        if self.gpu_layers is not None:
            return self.gpu_layers
        names = read_gguf(self.llama, path)
        blocks = 1 + max(int(g[1]) for n in names if (g := re.match(r"blk\.(\d+)\.", n)))
        share = (free_gpu_gb() - 1.8) / (path.stat().st_size / 1e9)
        return 999 if share >= 1 else max(0, int(blocks * share))


# ------------------------------------------------------------------ texts
def windows(tok, folder, starts, rows):
    """For every start position, `rows` sequences of 129 tokens from every .txt file."""
    files = sorted(folder.glob("*.txt"))
    if not files:
        raise SystemExit(f"There are no .txt files in {folder.name}/.")
    out = []
    for start in starts:
        for path in files:
            text = path.read_text(encoding="utf-8", errors="replace")
            j = int(len(text) * start)
            ids = tok.encode(text[j:j + 24000], add_special_tokens=False, verbose=False)
            n = min(rows, len(ids) // 129)
            if not n:
                raise SystemExit(f"{path.name} is too short (use files of at least 100,000 characters).")
            out.append(np.array(ids[:n * 129], np.int32).reshape(n, 129))
    return np.concatenate(out)


def prepare_texts(run_):
    if (run_.dir / "calibration.txt").exists():
        return
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(run_.model)
    calib = windows(tok, TEXTS, CALIBRATION, 16)
    np.save(run_.dir / "sensitivity_tokens.npy", windows(tok, TEXTS, [SENSITIVITY], 8))
    (run_.dir / "calibration.txt").write_text(
        "".join(tok.decode(x[:, :-1].ravel()) for x in np.split(calib, len(calib) // 16)), encoding="utf-8")


# ------------------------------------------------------------------ llama.cpp stages
def convert(run_):
    """Uncompressed (bf16) GGUF."""
    if run_.gguf("bf16").exists():
        return
    env = dict(os.environ, PYTHONPATH=str(run_.llama / "gguf-py") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    temporary = run_.dir / "bf16.tmp.gguf"
    run([sys.executable, run_.llama / "convert_hf_to_gguf.py", run_.snapshot(), "--outtype", "bf16",
         "--outfile", temporary], run_.dir / "convert.log", env)
    temporary.rename(run_.gguf("bf16"))


def quantize(run_, name, extra=()):
    target = run_.gguf(name)
    if target.exists():
        return
    temporary = run_.dir / f"{name}.tmp.gguf"
    run([binary(run_.llama, "llama-quantize"), "--imatrix", run_.gguf("imatrix"), *extra,
         run_.gguf("bf16"), temporary, "Q4_K_M"], run_.dir / f"quantize_{name}.log")
    temporary.rename(target)
    run_.note(f"bytes_{name}", target.stat().st_size)


def baseline(run_):
    """llama.cpp's importance matrix, and Q4_K_M with it: the reference size."""
    if not run_.gguf("imatrix").exists():
        temporary = run_.dir / "imatrix.tmp.gguf"
        run([binary(run_.llama, "llama-imatrix"), "-m", run_.gguf("bf16"), "-f", run_.dir / "calibration.txt",
             "-ngl", run_.layers_on_gpu(run_.gguf("bf16")), "-c", "512", "-b", "512", "-o", temporary],
            run_.dir / "imatrix.log")
        temporary.rename(run_.gguf("imatrix"))
    quantize(run_, "q4km_im")


# ------------------------------------------------------------------ activity and sensitivity
def load_model(run_):
    import transformers
    config = transformers.AutoConfig.from_pretrained(run_.model)
    cls = getattr(transformers, (config.architectures or [""])[0], transformers.AutoModelForCausalLM)
    m = cls.from_pretrained(run_.model, dtype=torch.bfloat16).eval()
    m.requires_grad_(False)
    text = m.model.language_model if hasattr(m.model, "language_model") else m.model
    return m, text


def one_layer_at_a_time(layer):
    """Keep the layer in RAM and move it to the GPU only while it computes."""
    from torch.utils.checkpoint import checkpoint
    original = layer.forward

    def on_gpu(*a, **k):
        in_ram = []
        for mod in layer.modules():       # the objects are swapped, not .data: autograd keeps the GPU copy
            for name, p in mod._parameters.items():
                if p is not None:
                    in_ram.append((mod._parameters, name, p))
                    mod._parameters[name] = torch.nn.Parameter(p.cuda(), requires_grad=False)
            for name, b in mod._buffers.items():
                if b is not None:
                    in_ram.append((mod._buffers, name, b))
                    mod._buffers[name] = b.cuda()
        try:
            return original(*a, **k)
        finally:
            for where, name, x in in_ram:
                where[name] = x

    def forward(*a, **k):
        if torch.is_grad_enabled():      # going back recomputes the layer: only its inputs are stored
            return checkpoint(on_gpu, *a, use_reentrant=False, **k)
        return on_gpu(*a, **k)

    layer.forward = forward


def statistics(run_):
    """RMS activity of every input channel and Fisher-style sensitivity of every output channel."""
    target = run_.dir / "statistics.pt"
    if target.exists():
        return
    t0 = time.time()
    m, text = load_model(run_)
    head = m.get_output_embeddings()
    head.cuda()
    for name, child in text.named_children():
        if name != "layers":
            child.cuda()
    mats = {f"{i}.{n}": x for i, layer in enumerate(text.layers) for n, x in layer.named_modules()
            if isinstance(x, torch.nn.Linear)}
    for layer in text.layers:
        one_layer_at_a_time(layer)
    z = torch.tensor(np.load(run_.dir / "sensitivity_tokens.npy"), dtype=torch.long, device="cuda")
    batches = z.split(4)
    total = {n: 0 for n in mats}
    seen = {n: 0 for n in mats}
    accumulated = {n: torch.zeros(x.out_features, device="cuda") for n, x in mats.items()}

    def activity(n):
        def hook(mod, args):
            x = args[0].reshape(-1, args[0].shape[-1]).float()
            total[n] = total[n] + x.square().sum(0)
            seen[n] += len(x)
        return hook

    hooks = [x.register_forward_pre_hook(activity(n)) for n, x in mats.items()]
    with torch.no_grad():
        for i, x in enumerate(batches):
            text(x[:, :-1], use_cache=False)
            print(f"  activity {i + 1}/{len(batches)} ({time.time() - t0:.0f} s)", flush=True)
    for h in hooks:
        h.remove()
    missing = [n for n in mats if not seen[n]]
    if missing:
        raise SystemExit(f"Matrices that are not used when predicting, not supported: {missing[:5]}")

    def sensitivity(n):
        def hook(mod, args, y):
            if y.requires_grad:
                def add(d):                    # returns nothing: the gradient is not changed
                    accumulated[n].add_(d.reshape(-1, d.shape[-1]).float().square().mean(0))
                y.register_hook(add)
        return hook

    hooks = [x.register_forward_hook(sensitivity(n)) for n, x in mats.items()]
    torch.manual_seed(475)
    for i, x in enumerate(batches):
        ids = None
        for j in range(3):                     # one forward and backward per sample, to fit on the GPU
            e = text.get_input_embeddings()(x[:, :-1]).detach().requires_grad_()
            h = text(inputs_embeds=e, use_cache=False).last_hidden_state
            logits = head(h[:, ::2]).flatten(0, 1).float()
            prob = logits.detach().softmax(-1)
            if ids is None:                    # targets sampled from the model's own predictions
                ids = [torch.multinomial(prob, 1) for _ in range(3)]
            g = -prob
            g.scatter_add_(1, ids[j], torch.ones_like(ids[j], dtype=torch.float))
            torch.autograd.backward(logits, g)
            del e, h, logits, prob, g
        print(f"  sensitivity {i + 1}/{len(batches)} ({time.time() - t0:.0f} s)", flush=True)
    for h in hooks:
        h.remove()
    torch.save({n: ((total[n] / seen[n]).sqrt().clamp_min(1e-10).cpu(),
                    (accumulated[n] / (3 * len(batches))).clamp_min(1e-30).sqrt().cpu()) for n in mats}, target)
    del m, text, mats, accumulated, total
    gc.collect()
    torch.cuda.empty_cache()


# ------------------------------------------------------------------ damage of every type
def hf_matrices(run_):
    """Original matrices of the checkpoint, read one layer at a time (bf16 bits)."""
    from safetensors import safe_open
    layers = {}
    for path in sorted(run_.snapshot().glob("*.safetensors")):
        with safe_open(path, framework="pt") as f:
            for key in f.keys():
                g = re.match(r"(?:model\.(?:language_model\.)?)layers\.(\d+)\.(.+)\.weight$", key)
                if g:
                    layers.setdefault(int(g[1]), []).append((g[2], path, key))

    def read(i, width):
        out = {}
        for n, path, key in layers[i]:
            with safe_open(path, framework="pt") as f:
                shape = f.get_slice(key).get_shape()
                if len(shape) == 2 and shape[1] == width:
                    t = f.get_tensor(key)
                    if t.dtype != torch.bfloat16:
                        raise SystemExit("Only checkpoints stored in bfloat16 are supported.")
                    out[f"{i}.{n}"] = t.contiguous().view(torch.int16).numpy()
        return out
    return read


def sort_rows(w):
    return torch.from_numpy(w).cuda().sort(dim=1).values.cpu().numpy()


def match(gguf_w, source, stats):
    """Activity per column and sensitivity per row in GGUF order.

    The conversion can merge and reorder matrices, so rows and columns are matched by the weights' bits.
    """
    keys, where = {}, []
    for n, w in source.items():
        for f, k in enumerate(sort_rows(w)):
            keys[k.tobytes()] = (n, f)
    for k in sort_rows(gguf_w):
        where.append(keys[k.tobytes()])
    first = where[0][0]
    rows = np.stack([source[n][f] for n, f in where[:64]])
    perm = np.empty(gguf_w.shape[1], int)
    perm[np.lexsort(gguf_w[:64])] = np.lexsort(rows)          # GGUF column j = original column perm[j]
    for r in (0, len(where) // 2, len(where) - 1):
        n, f = where[r]
        if not np.array_equal(gguf_w[r], source[n][f][perm]):
            raise SystemExit("Could not match the GGUF columns with the checkpoint.")
    a = stats[first][0].numpy()[perm]
    for n in {n for n, _ in where}:
        if not torch.allclose(stats[n][0], stats[first][0], rtol=1e-3):
            raise SystemExit("Matrices merged in the GGUF file receive different inputs.")
    g = np.array([float(stats[n][1][f]) for n, f in where], np.float32)
    return a, g


class Ggml:
    """ggml's own quantizers, to measure in memory the error of every type."""

    def __init__(self, llama):
        import ctypes
        from concurrent.futures import ThreadPoolExecutor
        from gguf import GGMLQuantizationType as T
        self.ct = ctypes
        folder = binary(llama, "llama-quantize").parent
        if os.name == "nt":
            os.add_dll_directory(str(folder))
        self.lib = ctypes.CDLL(str(folder / ("ggml-base.dll" if os.name == "nt" else "libggml-base.so")))
        self.lib.ggml_quantize_chunk.restype = ctypes.c_size_t
        self.lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                                 ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
        self.lib.ggml_row_size.restype = ctypes.c_size_t
        self.lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
        self.id = {t: int(T[t.upper()]) for t in TYPES}
        self.threads = ThreadPoolExecutor(os.cpu_count())

    def quantize(self, kind, w, importance):
        """float32 [rows, width] -> quantized bytes, their reconstruction and bytes per row."""
        ct = self.ct
        rows, width = w.shape
        per_row = self.lib.ggml_row_size(self.id[kind], width)
        q, y = np.empty((rows, per_row), np.uint8), np.empty_like(w)
        imp = None if importance is None else importance.ctypes.data
        back = getattr(self.lib, f"dequantize_row_{kind.replace('_k', '_K')}")

        def piece(i):
            n = min(32, rows - i)
            self.lib.ggml_quantize_chunk(self.id[kind], w[i:].ctypes.data, q[i:].ctypes.data, 0, n, width, imp)
            back(ct.c_void_p(q[i:].ctypes.data), ct.c_void_p(y[i:].ctypes.data), ct.c_int64(n * width))

        piece(0)                                    # the first call builds the tables, alone
        list(self.threads.map(piece, range(32, rows, 32)))
        return q, y, per_row


def eligible(reference, q4, layers):
    """Matrices of the model's own layers that llama.cpp quantizes and that accept these types.

    Extra blocks after the last layer (such as the next-token prediction block of Qwen3.8) are left as they are.
    """
    return [n for n, t in reference.items()
            if (g := re.match(r"blk\.(\d+)\.", n)) and int(g[1]) < layers and len(t.shape) == 2
            and q4[n].tensor_type.name not in ("F32", "F16", "BF16") and int(t.shape[0]) % 256 == 0]


def damage(run_):
    target = run_.dir / "damage.pt"
    if target.exists():
        return
    reference, q4, im = (read_gguf(run_.llama, run_.gguf(n)) for n in ("bf16", "q4km_im", "imatrix"))
    ggml, read = Ggml(run_.llama), hf_matrices(run_)
    stats = torch.load(run_.dir / "statistics.pt")
    layers = 1 + max(int(n.split(".")[0]) for n in stats)
    names = eligible(reference, q4, layers)
    if not names:
        raise SystemExit("No matrix of this model accepts these GGUF types (row width must divide by 256).")
    size = np.zeros((len(names), len(TYPES)))
    harm = np.zeros_like(size)
    done, checked, t0 = 0, None, time.time()
    partial = run_.dir / "damage.partial.pt"
    if partial.exists():
        z = torch.load(partial, weights_only=False)
        if z["names"] == names:
            size, harm, done = z["size"], z["harm"], z["done"]
    for i, n in enumerate(names):
        if i < done:
            continue
        t = reference[n]
        width, rows = int(t.shape[0]), int(t.shape[1])
        raw = np.array(t.data, copy=True).view(np.int16).reshape(rows, width)
        a, g = match(raw, read(int(n.split(".")[1]), width), stats)
        importance = None
        if f"{n}.in_sum2" in im:
            importance = (np.array(im[f"{n}.in_sum2"].data, np.float32).ravel()
                          / float(np.array(im[f"{n}.counts"].data).ravel()[0])).astype(np.float32)
        w = torch.from_numpy(raw[::STEP].copy()).view(torch.bfloat16).float().numpy()
        weight = (torch.from_numpy(a).cuda().square()[None, :]
                  * torch.from_numpy(g[::STEP]).cuda().square()[:, None])
        wg = torch.from_numpy(w).cuda()
        for k, kind in enumerate(TYPES):
            q, y, per_row = ggml.quantize(kind, w, importance)
            harm[i, k] = float(((torch.from_numpy(y).cuda() - wg).square() * weight).sum()) * rows / len(w)
            size[i, k] = per_row * rows
        current = q4[n].tensor_type.name.lower()
        if checked is None and current in TYPES:     # the in-memory quantizer must equal llama-quantize
            q = ggml.quantize(current, w, importance)[0]
            real = np.array(q4[n].data).view(np.uint8).reshape(rows, -1)[::STEP]
            checked = round(float((q == real).mean()) * 100, 3)
            run_.note("equal_to_llama_quantize_pct", checked)
        if i % 25 == 0 or i == len(names) - 1:
            print(f"  damage {i + 1}/{len(names)} ({time.time() - t0:.0f} s) {n}", flush=True)
            torch.save(dict(size=size, harm=harm, names=names, done=i + 1), partial)
    torch.save(dict(size=size, harm=harm, names=names), target)


# ------------------------------------------------------------------ allocation
def allocate(harm, size, budget):
    """Least total damage with at most `budget` bytes: Lagrange multiplier, then fill what is left."""
    low, high = -80., 40.
    for _ in range(80):
        mid = (low + high) / 2
        k = (harm + 2. ** mid * size).argmin(1)
        low, high = (mid, high) if size[np.arange(len(size)), k].sum() > budget else (low, mid)
    k = (harm + 2. ** high * size).argmin(1)
    row = np.arange(len(size))
    while True:          # spend what is left on the largest damage avoided per byte
        free = budget - size[row, k].sum()
        extra, gain = size - size[row, k][:, None], harm[row, k][:, None] - harm
        v = np.where((extra > 0) & (extra <= free) & (gain > 0), gain / np.maximum(extra, 1), 0)
        if v.max() <= 0:
            return k
        i, j = np.unravel_index(v.argmax(), v.shape)
        k[i] = j


def mix(run_, percent):
    """A GGUF file with `percent` % of the size of Q4_K_M with imatrix."""
    name = f"sens{percent:g}"
    z = torch.load(run_.dir / "damage.pt", weights_only=False)
    ref = read_gguf(run_.llama, run_.gguf("q4km_im"))
    total = run_.gguf("q4km_im").stat().st_size
    fixed = total - sum(ref[n].n_bytes for n in z["names"])
    k = allocate(z["harm"], z["size"], total * percent / 100 - fixed)
    plan = run_.dir / f"{name}.txt"
    plan.write_text("\n".join(f"{re.escape(n)}={TYPES[j]}" for n, j in zip(z["names"], k)))
    run_.note(f"types_{name}", {t: int((k == i).sum()) for i, t in enumerate(TYPES)})
    quantize(run_, name, extra=["--tensor-type-file", plan])
    return name


# ------------------------------------------------------------------ quality
def evaluate(run_, names, others):
    """Perplexity and agreement with the uncompressed model on parts of the texts not used to calibrate."""
    from transformers import AutoTokenizer
    tokens_path = run_.dir / "test_tokens.bin"
    if not tokens_path.exists():
        tok = AutoTokenizer.from_pretrained(run_.model)
        parts = [windows(tok, TEXTS, start, 16) for start in TEST]
        seen = sum(len(p) for p in parts)
        if TEST_TEXTS.exists() and list(TEST_TEXTS.glob("*.txt")):
            parts.append(windows(tok, TEST_TEXTS, [0], 64))
        all_ = np.concatenate(parts)
        order = np.random.default_rng(0).permutation(len(all_))     # any first part is a fair sample
        all_[order].tofile(tokens_path)
        np.save(run_.dir / "test_is_same_texts.npy", order < seen)
    total = len(np.fromfile(tokens_path, np.int32)) // 129
    same = np.load(run_.dir / "test_is_same_texts.npy")
    exe = binary(run_.llama, "llama-quantize").parent / ("eval.exe" if os.name == "nt" else "eval")
    if not exe.exists():
        raise SystemExit(f"{exe} not found: build the evaluator (see README).")

    files = {"bf16": run_.gguf("bf16"), **{n: run_.gguf(n) for n in names}, **others}
    predictions = {}
    for n, path in files.items():
        out = run_.dir / f"{n}.eval"
        if not out.exists() or out.stat().st_size < total * 1024:
            print(f"  evaluating {n} ({total} sequences)", flush=True)
            run([exe, path, tokens_path, out, run_.layers_on_gpu(path)], run_.dir / f"eval_{n}.log")
        raw = np.fromfile(out, np.int32).reshape(total, 2, 128)
        predictions[n] = (raw[:, 0].copy().view(np.float32), raw[:, 1])

    lp0, top0 = predictions["bf16"]
    table = {}
    for n, (lp, top) in predictions.items():
        row = dict(bytes=files[n].stat().st_size, perplexity=round(float(np.exp(-lp.mean())), 4),
                   agreement=round(float((top == top0).mean() * 100), 3))
        for label, mask in (("same_texts", same), ("other_texts", ~same)):
            if mask.any():
                row[f"agreement_{label}"] = round(float((top[mask] == top0[mask]).mean() * 100), 3)
        table[n] = row
    main_ = names[-1]
    for n, (lp, top) in predictions.items():
        if n not in (main_, "bf16"):          # paired difference per sequence, with its standard error
            d_top = ((predictions[main_][1] == top0).mean(1) - (top == top0).mean(1)) * 100
            table[f"{main_}_minus_{n}"] = dict(
                agreement_points=[round(float(d_top.mean()), 4), round(float(d_top.std() / total ** .5), 4)])
    run_.note("evaluation", table)
    print(f"\n{'model':<14}{'GB':>8}{'perplexity':>12}{'agreement %':>13}")
    for n in files:
        print(f"{n:<14}{table[n]['bytes'] / 1e9:>8.2f}{table[n]['perplexity']:>12.3f}{table[n]['agreement']:>13.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hugging Face model ID or local folder")
    ap.add_argument("--size", type=float, default=95, help="size as %% of Q4_K_M with imatrix (default 95)")
    ap.add_argument("--llama", default=HERE / "llama.cpp", help="llama.cpp folder, already built")
    ap.add_argument("--work", help="folder for the large files (default models/)")
    ap.add_argument("--gpu-layers", type=int, help="layers llama.cpp puts on the GPU (default: what fits)")
    ap.add_argument("--evaluate", action="store_true", help="measure quality after quantizing")
    ap.add_argument("--compare", nargs="*", default=[], metavar="NAME=FILE.gguf", help="other files to evaluate")
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("An NVIDIA GPU with CUDA is required.")
    r = Run(args)
    t0 = time.time()
    for title, stage in (("texts", prepare_texts), ("conversion", convert), ("imatrix and Q4_K_M", baseline),
                         ("activity and sensitivity", statistics), ("damage of every type", damage)):
        print(f"== {title} {time.strftime('%H:%M:%S')}", flush=True)
        stage(r)
    print(f"== quantization {time.strftime('%H:%M:%S')}", flush=True)
    name = mix(r, args.size)
    if args.evaluate:
        print(f"== evaluation {time.strftime('%H:%M:%S')}", flush=True)
        evaluate(r, ["q4km_im", name], {k: Path(v) for k, v in (c.split("=", 1) for c in args.compare)})
    print(f"\nDone in {(time.time() - t0) / 60:.0f} min: {r.gguf(name)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    main()
