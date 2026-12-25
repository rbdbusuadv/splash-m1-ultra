"""Export real native rows for gguf_prepared_projection_test from local Qwen4 checkpoints.

Pass the oQ45 resolved assembly, the directory with the two UD-Q4_K_M GGUF
parts and a new private directory for the fixtures. With --all-layers, pass
only the oQ45 assembly and output directory for AF8G64 across the 40 target
layers and final mixer. These weights must stay local. No tensors are
converted to another precision.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

if Path(__file__).name == "export_prepared_weights.py" and Path(__file__).resolve().parent.name == "engine":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from install.delta import layout  # noqa: E402

# Logical output slot, segment offset, rows, input width, layer, MLX and GGUF names.
SEGMENTS = (
    ("gdn", 0, 8192, 2048, 0, "linear_attn.in_proj_qkv", "attn_qkv_gate"),
    ("gdn", 8192, 4096, 2048, 0, "linear_attn.in_proj_z", "attn_qkv_gate"),
    ("attn", 0, 8192, 2048, 3, "self_attn.q_proj", "attn_q"),
    ("attn", 8192, 512, 2048, 3, "self_attn.k_proj", "attn_k"),
    ("attn", 8704, 512, 2048, 3, "self_attn.v_proj", "attn_v"),
    ("out", 0, 2048, 4096, 0, "linear_attn.out_proj", "ssm_out"),
    ("up", 0, 8192, 256, 0, "attn_hyper_connection.input_mix_weight_up", "hc_attn_up"),
)


def index(files):
    entries = {}
    for file in sorted(files):
        with file.open("rb") as stream:
            spans = layout(file.name, stream, file.stat().st_size)
        for name, (kind, start, end) in spans.items():
            if name in entries:
                raise ValueError(f"duplicate tensor {name}")
            entries[name] = (file, kind, start, end)
    return entries


def read(entries, name, kind, length, check_only, first=0, size=None):
    file, actual, start, end = entries[name]
    if size is None:
        size = length
    if actual != kind or end - start != size or first + length > size:
        raise ValueError(f"unexpected tensor type, shape or size for {name}")
    if not check_only:
        with file.open("rb") as stream:
            stream.seek(start + first)
            data = stream.read(length)
            if len(data) != length:
                raise ValueError(f"short read for {name}")
            return data


def affine(entries, quant, name, n, k, check_only):
    spec = quant.get(name, quant)
    if (spec["mode"], spec["bits"], spec["group_size"]) != ("affine", 8, 64):
        raise ValueError(f"expected AF8G64 for {name}")
    groups = n * k // 64
    codes = read(entries, name + ".weight", ("U32", [n, k // 4]), n * k, check_only)
    kind = ("BF16", [n, k // 64])
    scales = read(entries, name + ".scales", kind, groups * 2, check_only)
    biases = read(entries, name + ".biases", kind, groups * 2, check_only)
    if check_only:
        return
    # Same native layout as gguf_reference::mlxNative. Preserve the BF16 bits.
    out = bytearray(groups * 68)
    out[0::68], out[1::68] = scales[0::2], scales[1::2]
    out[2::68], out[3::68] = biases[0::2], biases[1::2]
    for i in range(64):
        out[4 + i :: 68] = codes[i::64]
    return out


def q80(entries, name, n, k, check_only, fused, offset):
    # ggml type 8 is Q8_0, 34 bytes per block of 32. The fused GDN tensor
    # holds 8,192 QKV rows followed by 4,096 gate rows.
    row_bytes = (k // 32) * 34
    total = 12288 if fused else n
    data = read(
        entries,
        name,
        (8, (k, total)),
        n * row_bytes,
        check_only,
        first=offset * row_bytes if fused else 0,
        size=total * row_bytes,
    )
    if not fused or check_only:
        return data
    # GgufPreparation.cpp sourceRow groups both V and Z by key head.
    # Leave the initial Q and K rows in their original order.
    head = 128 * row_bytes
    base = (n - 4096) * row_bytes
    out = bytearray(data)
    for dst in range(32):
        src = (dst % 2) * 16 + dst // 2
        start = base + src * head
        target = base + dst * head
        out[target : target + head] = data[start : start + head]
    return out


def all_segments():
    # The safetensors GDN weights have separate QKV and Z modules, already
    # in native order (SafetensorsImage.cpp mixer). Only GGUF needs q80()'s
    # permutation. Each fourth layer has full attention, starting at layer 3.
    for layer in range(40):
        prefix = f"language_model.model.layers.{layer}."
        tag = f"layer-{layer}-"
        full = layer % 4 == 3
        mixer = "attn" if full else "gdn"
        for group, offset, n, k, _, module, _ in SEGMENTS:
            if group == mixer:
                yield tag + group, offset, n, k, prefix + module
        module = "self_attn.o_proj" if full else "linear_attn.out_proj"
        yield tag + "out", 0, 2048, 4096, prefix + module
        for branch in ("attn", "mlp"):
            module = f"{branch}_hyper_connection.input_mix_weight_up"
            yield tag + branch + "-up", 0, 8192, 256, prefix + module
    yield (
        "final-up",
        0,
        8192,
        256,
        "language_model.model.hyper_connection_mixer.input_mix_weight_up",
    )


def export_all(args, mlx, quant):
    segments = list(all_segments())
    names = {row[-1] for row in segments}
    # Check coverage against the actual target, omitting MTP and the PLE
    # key's 8192-column output stride (unlike QKV's 12544 or 9216).
    dimensions = {(n, k // 4) for _, _, n, k, _ in segments}
    found = set()
    for key, (_, (dtype, shape), _, _) in mlx.items():
        if not key.startswith("language_model.model.") or not key.endswith(".weight"):
            continue
        if ".ple." in key or dtype != "U32" or tuple(shape) not in dimensions:
            continue
        module = key.removesuffix(".weight")
        spec = quant.get(module, quant)
        if (spec["mode"], spec["bits"], spec["group_size"]) == ("affine", 8, 64):
            found.add(module)
    if found != names or len(names) != 211:
        raise ValueError(f"unexpected target projections: {sorted(found ^ names)}")
    # Manifest maps each fixture to its checkpoint tensor. Verification can
    # also use shasum -a 256 -c SHA256SUMS inside the private directory.
    manifest = {}
    hashes = []
    if not args.check_only:
        args.output.mkdir(mode=0o700)
    for tag, offset, n, k, module in segments:
        data = affine(mlx, quant, module, n, k, args.check_only)
        if args.check_only:
            continue
        name = f"af8g64-{tag}-{offset}.bin"
        with (args.output / name).open("xb") as file:
            file.write(data)
        hashes.append(f"{hashlib.sha256(data).hexdigest()}  {name}\n")
        manifest[name] = dict(module=module, n=n, k=k, offset=offset)
    if not args.check_only:
        (args.output / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )
        (args.output / "SHA256SUMS").write_text("".join(hashes))
    print(
        "AF8G64 metadata verified: 40 layers + final mixer, 161 projections, 211 segments"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assembly", type=Path)
    parser.add_argument("gguf_dir", nargs="?", type=Path)
    parser.add_argument("--all-layers", action="store_true")
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="verify metadata without reading tensors or writing files",
    )
    args = parser.parse_args()
    if args.all_layers != (args.gguf_dir is None):
        parser.error(
            "pass gguf_dir for paired fixtures only, omit it with --all-layers"
        )
    quant = json.loads((args.assembly / "config.json").read_text())["quantization"]
    mlx = index((args.assembly / "target").glob("*.safetensors"))
    if args.all_layers:
        return export_all(args, mlx, quant)
    gguf = index(args.gguf_dir.glob("*.gguf"))
    if not args.check_only:
        args.output.mkdir(mode=0o700)
    for group, offset, n, k, layer, module, tensor in SEGMENTS:
        a = f"language_model.model.layers.{layer}.{module}"
        b = f"blk.{layer}.{tensor}.weight"
        af = affine(mlx, quant, a, n, k, args.check_only)
        q = q80(gguf, b, n, k, args.check_only, group == "gdn", offset)
        if args.check_only:
            print(
                f"{group} offset={offset} shape={n}x{k} AF8G64 and Q8_0 headers verified"
            )
            continue
        for fmt, data in (("af8g64", af), ("q80", q)):
            file = args.output / f"{fmt}-{group}-{offset}.bin"
            with file.open("xb") as stream:
                stream.write(data)
            print(hashlib.sha256(data).hexdigest(), file.name)


if __name__ == "__main__":
    main()
