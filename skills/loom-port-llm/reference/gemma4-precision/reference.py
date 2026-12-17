"""Build a separate numerical reference from a Gemma 4 12B example package."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil

from epoch import commands


ROOT = Path(__file__).resolve().parent
WEIGHT_SHA = "0a270ec9fe6b34f4a0d33992b6135117b484ebc4766ab76b51d4ae8c457e4c42"
SHAPE = dict(arch="gemma4", layers=48, hidden=3840, ffn=15360, vocab=262144,
             heads=16, kv_heads=8, kv_heads_global=1, head_dim=512, head_dim_swa=256,
             sliding_window=1024, global_layers=list(range(5, 48, 6)), draft=None,
             tied_embeddings=True, kv_shared_from=None, final_softcap=30.0)


def checked_card(cfg, card, mode):
    if mode not in ("replay", "cpu"):
        raise ValueError("choose replay or cpu")
    if "reference_profile" in cfg:
        raise ValueError("build from the original example package")
    for key, expected in SHAPE.items():
        if key not in cfg or cfg[key] != expected:
            raise ValueError(f"unsupported Gemma 4 geometry or drafting: {key}")
    chat = card["variants"]["gguf"]["services"]["chat"]
    preset = card["presets"]["chat"]
    if (preset["variant"] != "gguf" or preset["programs"] != "source"
            or card["programs"]["source"]["libraries"] != ["program/llm.loom"]
            or chat["tokenizers"]["text"] != "tokenizer.json"):
        raise ValueError("expected the undrafted GGUF example package")
    weights = Path(cfg["gguf"])
    if (weights.name != str(weights) or not weights.name.endswith(".gguf")
            or chat["parameters"]["model"]["files"] != [
                {"path": "parameter/" + weights.name, "format": "gguf"}]):
        raise ValueError("expected one GGUF file under parameter/")
    chat["config"].update({"llm.logits": True, "llm.logprobs": True})
    # Replay is opt-in and needs a runtime that understands the Gemma 4 stride.
    execution = preset["execution"]
    execution.update(checkpoint_capacity=4, prefix_cache_capacity=0, gemma4_replay_stride=2)
    if mode == "replay":
        # Below the 64-row GEMM transition, both prefill paths use matvecs.
        execution["prefill_capacity"] = 32
    else:
        execution.update(rows=4, context_capacity=4096, max_tokens=4096, prefill_capacity=512)
    return weights


def generate(text):
    # Reuse this build's cache addressing, penalty policy, sampler and logits ABI.
    # The reference head writes logits. Use the sampler's k=1 path for greedy
    # requests too, since the fused head's argmax partials do not exist here.
    blocks = []
    for name in ("g_kv_offset", "g_k_scale_minimum", "g_penalty_record", "g_penalty_record_p",
                 "g_hist_penalize", "g_head_topk", "g_head_select", "g_logits_export"):
        match = re.findall(r"^(?:kernel|func)\.def [^\n]*@" + name + r"\(.*?^\}$", text, re.M | re.S)
        if len(match) != 1:
            raise ValueError(f"expected one definition of {name}")
        block = match[0]
        if name == "g_head_topk":
            block = replace_once(block, "%selects = scalar.ori %sampled, %penalized : i1",
                                 "%selects = scalar.constant true : i1")
        if name == "g_head_select":
            block = replace_once(block, "%plain_greedy = scalar.andi %greedy, %unpenalized : i1",
                                 "%plain_greedy = scalar.constant false : i1")
        if name == "g_logits_export":
            # The kit caps in the exporter and sampler, after penalties. Preserve
            # that ordering and the encoded penalty escape, and cap only once.
            start = block.index("      %sc_y2 =")
            end = block.index("      %sc_cap =", start)
            block = (block[:start] + "      %sc_t = func.call @gemma4_tanhf(%sc_y) : (f32) -> (f32)\n"
                     + block[end:])
        blocks.append(block)
    declarations = "\n".join(line for line in text.splitlines()
                             if line.startswith(("target.decl ", "amdgpu.target<", "config.")))
    for key in ("tokens", "spans"):
        declarations = replace_once(declarations, f"@llm.{key} : %value: index where [range(%value, 1, 8192)]",
                                    f"@llm.{key} : %value: index where [range(%value, 1, 512)]")
    kernels = [(ROOT / f"{name}.loom").read_text(encoding="utf-8")
               for name in ("math", "core", "attention")]
    return "\n\n".join([declarations, kernels[0], *blocks, *kernels[1:], commands()]) + "\n"


def replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError(f"unexpected example ABI: {before}")
    return text.replace(before, after)


def build(source, output, mode):
    if output.exists() or output.resolve().is_relative_to(source.resolve()):
        raise ValueError("use a new directory outside the input package")
    cfg = json.loads((source / "llm_config.json").read_text(encoding="utf-8"))
    card = json.loads((source / "model.json").read_text(encoding="utf-8"))
    weight = checked_card(cfg, card, mode)
    path = source / "parameter" / weight
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != WEIGHT_SHA:
            raise ValueError("GGUF hash differs from the pinned Q4_K_M layout")
    llm = (source / "program/llm.loom").read_text(encoding="utf-8")
    for marker in ("@g_logits_export(", "@llm_advance(", "%gemm = index.cmp uge, %t, %c64 : index"):
        if marker not in llm:
            raise ValueError(f"unexpected source program, missing {marker}")
    if mode == "cpu":
        llm = generate(llm)
    output.mkdir()
    (output / "parameter").mkdir()
    link = output / "parameter" / weight
    try:
        link.symlink_to(path.resolve())
    except OSError as exc:
        # Windows accounts without symlink privileges can use a same-volume link.
        if getattr(exc, "winerror", None) != 1314:
            raise
        link.hardlink_to(path.resolve())
    (output / "program").mkdir()
    for name in ("program/prepare.loom", "program/control.loom", "program/storage.loom",
                 "program/service.loom", "weights.loom", "tokenizer.json"):
        shutil.copyfile(source / name, output / name)
    (output / "program/llm.loom").write_text(llm, encoding="utf-8", newline="\n")
    cfg["reference_profile"] = {
        "name": mode, "gguf_sha256": WEIGHT_SHA,
        "program_sha256": hashlib.sha256(llm.encode("utf-8")).hexdigest(),
    }
    for name, data in (("llm_config", cfg), ("model", card)):
        (output / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--mode", choices=("replay", "cpu"), required=True)
    args = cli.parse_args()
    build(args.source, args.output, args.mode)
