#!/usr/bin/env python3
# Convert the ACE Music V1 Flash checkpoints to GGUF, native dtype byte perfect.
# Reads checkpoints/, writes models/. Run ./checkpoints.sh first.
#
# Components (HF repo -> GGUF):
#   ACE-Music-V1-Flash/decoder/ -> ACE-Music-V1-Flash-decoder-F32.gguf
#                                   (EAR_VAE2 spectral audio decoder as
#                                    shipped, with the config values the
#                                    loader reads; every rearrangement
#                                    happens at load in audio-decoder.h)
#   ACE-Music-V1-Flash/dit/ -> ACE-Music-V1-Flash-dit-BF16.gguf
#                                   (the flow matching DiT as shipped: two
#                                    Qwen3.5 text encoders, the bidirectional
#                                    backbone with its refiner rows and the
#                                    projections around it, with the config
#                                    json, the BPE of dit/tokenizer and the
#                                    language identification model of
#                                    py3langid 0.3.0 cut to the languages the
#                                    DiT was trained with)
#   ACE-Music-V1-Flash/lm/ -> ACE-Music-V1-Flash-lm-BF16.gguf
#                                   (the looped Qwen3.5 language model as
#                                    shipped, its loop weights under loop.,
#                                    with both config jsons and the BPE of
#                                    lm/tokenizer.json)
#   ACE-Music-V1-Flash/encoder/ -> ACE-Music-V1-Flash-encoder-BF16.gguf
#                                   (ace_spec_encoder_v2 of
#                                    romananderson/ACE-Music-V1-Flash-utils,
#                                    Apache-2.0: a VAE encoder trained to
#                                    the latents of the decoder, as shipped
#                                    without its closed loop refiner, with
#                                    its config values and the window of its
#                                    reference tiling)
#   ACE-Music-V1-Flash/tokenizer/ -> ACE-Music-V1-Flash-tokenizer-F32.gguf
#                                   (the LM audio tokenizer of
#                                    HoppouAI/ACE-Music-v1-Flash-LM-Audio-Tokenizer,
#                                    ACE Music v1 Flash Community License:
#                                    the LoRA of the language model and the
#                                    projector of the VAE latents as shipped,
#                                    with its LoRA scale and the windows of
#                                    its reference tokenize)
#   MERT-v2-FullSong/ -> MERT-v2-FullSong-F32.gguf
#                                   (the audio encoder: mel frontend tables,
#                                    ConvNeXt subsampling and conformer layers,
#                                    with its config json)
#   SheetSage2/ -> SheetSage2-F32.gguf
#                                   (the audio to score head over MERT: the LoRA
#                                    factors of the attention projections, the
#                                    layer mix, the encoder projection and the
#                                    BART decoder as shipped, with the config
#                                    json and the symbolic token tables; it
#                                    loads on the GGUF of its base model)

import os
import sys
import json
import struct
import numpy as np
import gguf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CHECKPOINT_DIR = os.path.join(SCRIPT_DIR, "checkpoints")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "models")

COMPONENTS = {
    "decoder":     "ACE-Music-V1-Flash/decoder",
    "dit":         "ACE-Music-V1-Flash/dit",
    "lm":          "ACE-Music-V1-Flash/lm",
    "encoder":     "ACE-Music-V1-Flash/encoder",
    "tokenizer":   "ACE-Music-V1-Flash/tokenizer",
    "mert":        "MERT-v2-FullSong",
    "transcriber": "SheetSage2",
}

def log(tag, msg):
    print("[%s] %s" % (tag, msg), file=sys.stderr, flush=True)

# Safetensors reader
def read_sf_header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n))
    meta.pop("__metadata__", None)
    return meta, 8 + n

def find_sf_files(model_dir):
    """Return the list of safetensors paths (single or sharded)."""
    for single in ("model.safetensors", "weights.safetensors", "ace_spec_encoder_v2.safetensors"):
        path = os.path.join(model_dir, single)
        if os.path.exists(path):
            return [path]
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index, "r", encoding="utf-8") as f:
            idx = json.load(f)
        shards = sorted(set(idx["weight_map"].values()))
        return [os.path.join(model_dir, s) for s in shards]
    raise FileNotFoundError("no safetensors in %s" % model_dir)

def stream_native_tensors(w, model_dir, tag, rename=None, skip=()):
    """Stream every safetensors tensor into the writer byte perfect in its native dtype."""
    BF16 = gguf.GGMLQuantizationType.BF16
    F32 = gguf.GGMLQuantizationType.F32
    count = 0
    skipped = 0
    for path in find_sf_files(model_dir):
        meta, data_start = read_sf_header(path)
        with open(path, "rb") as f:
            for name in sorted(meta):
                if name in skip:
                    skipped += 1
                    continue
                t = meta[name]
                f.seek(data_start + t["data_offsets"][0])
                raw = f.read(t["data_offsets"][1] - t["data_offsets"][0])
                out = rename(name) if rename else name
                # GGUF has no 0-d tensor: a scalar is one element
                shape = t["shape"] or [1]
                if t["dtype"] == "BF16":
                    arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
                    w.add_tensor(out, arr, raw_dtype=BF16)
                elif t["dtype"] == "F32":
                    arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
                    w.add_tensor(out, arr, raw_dtype=F32)
                else:
                    raise SystemExit("unexpected dtype %s for %s" % (t["dtype"], name))
                count += 1
    log(tag, "%d tensors, %d skipped" % (count, skipped))

# Keys of the decoder config.json that audio-decoder.h reads
DECODER_CONFIG_KEYS = ("latent_channels", "fft_size", "hop_size", "samples_per_latent", "chunk_frames", "chunk_overlap")

def convert_decoder():
    """ACE-Music-V1-Flash/decoder/ -> ACE-Music-V1-Flash-decoder-F32.gguf"""
    model_dir = os.path.join(CHECKPOINT_DIR, COMPONENTS["decoder"])
    out_path = os.path.join(OUTPUT_DIR, "ACE-Music-V1-Flash-decoder-F32.gguf")
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    w = gguf.GGUFWriter(out_path, arch="acemusic-decoder")
    w.add_name("ACE Music V1 Flash audio decoder")
    for key in DECODER_CONFIG_KEYS:
        w.add_uint32("acemusic-decoder." + key, cfg[key])
    stream_native_tensors(w, model_dir, "decoder")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    log("decoder", "wrote %s (%.1f MB)" % (out_path, os.path.getsize(out_path) / 1e6))

# The closed loop refiner of the encoder runs the decoder on its first estimate
# and corrects it from the spectral error. On generated songs it lowers the
# similarity to the true latents and the fidelity of the decoded audio, at six
# times the cost: the converter leaves it out.
ENCODER_SKIP_PREFIX = "residual_corrector."

def convert_encoder():
    """ACE-Music-V1-Flash/encoder/ -> ACE-Music-V1-Flash-encoder-BF16.gguf"""
    model_dir = os.path.join(CHECKPOINT_DIR, COMPONENTS["encoder"])
    out_path = os.path.join(OUTPUT_DIR, "ACE-Music-V1-Flash-encoder-BF16.gguf")
    path = find_sf_files(model_dir)[0]
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    cfg = json.loads(header["__metadata__"]["ace_spec_encoder_config"])
    if cfg.get("arch") != "AceSpecEncoderV2":
        raise SystemExit("%s: expected AceSpecEncoderV2, found %s" % (path, cfg.get("arch")))

    w = gguf.GGUFWriter(out_path, arch="acemusic-encoder")
    w.add_name("ACE Music V1 Flash VAE encoder (AceSpecEncoderV2 by romananderson)")
    for key in ("latent_dim", "seq_dim", "seq_layers", "seq_heads"):
        w.add_uint32("acemusic-encoder." + key, cfg[key])
    # encode_track of the reference: windows of 128 latent frames every 96
    w.add_uint32("acemusic-encoder.window_frames", 128)
    w.add_uint32("acemusic-encoder.stride_frames", 96)
    skip = {name for name in header if name.startswith(ENCODER_SKIP_PREFIX)}
    stream_native_tensors(w, model_dir, "encoder", skip=skip)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    log("encoder", "wrote %s (%.1f MB)" % (out_path, os.path.getsize(out_path) / 1e6))

def convert_tokenizer():
    """ACE-Music-V1-Flash/tokenizer/ -> ACE-Music-V1-Flash-tokenizer-F32.gguf"""
    model_dir = os.path.join(CHECKPOINT_DIR, COMPONENTS["tokenizer"])
    out_path = os.path.join(OUTPUT_DIR, "ACE-Music-V1-Flash-tokenizer-F32.gguf")
    lora = os.path.join(model_dir, "flash-audiotok-lm-lora.safetensors")
    projector = os.path.join(model_dir, "flash-audiotok-lm-projector.safetensors")
    with open(lora, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        meta = json.loads(f.read(n))["__metadata__"]

    w = gguf.GGUFWriter(out_path, arch="acemusic-tokenizer")
    w.add_name("ACE Music V1 Flash LM audio tokenizer (HoppouAI)")
    # flash_tokenize.py: the LoRA scales alpha / rank, the language model loops its
    # core twice, windows of 5000 frames every 4000, a frame within 400 of the edge of a
    # window weighs its distance to the edge
    w.add_float32("acemusic-tokenizer.lora_scale", float(meta["alpha"]) / float(meta["rank"]))
    w.add_uint32("acemusic-tokenizer.loop_depth", int(meta["loop_depth"]))
    w.add_uint32("acemusic-tokenizer.window_frames", 5000)
    w.add_uint32("acemusic-tokenizer.stride_frames", 4000)
    w.add_uint32("acemusic-tokenizer.edge_frames", 400)
    for path, prefix in ((lora, "lora."), (projector, "projector.")):
        header, start = read_sf_header(path)
        with open(path, "rb") as f:
            for name in sorted(header):
                t = header[name]
                if t["dtype"] != "F32":
                    raise SystemExit("unexpected dtype %s for %s" % (t["dtype"], name))
                f.seek(start + t["data_offsets"][0])
                raw = f.read(t["data_offsets"][1] - t["data_offsets"][0])
                w.add_tensor(prefix + name, np.frombuffer(raw, dtype=np.float32).reshape(t["shape"]),
                             raw_dtype=gguf.GGMLQuantizationType.F32)
        log("tokenizer", "%s: %d tensors" % (os.path.basename(path), len(header)))

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    log("tokenizer", "wrote %s (%.1f MB)" % (out_path, os.path.getsize(out_path) / 1e6))

def add_bpe(w, tokenizer_json, tag):
    """tokenizer.json -> token list, token types, merge list and pre-tokenizer name for bpe.h.

    The added tokens are typed apart from the vocabulary of the model, control when the
    tokenizer flags them special and user defined otherwise.

    The pre-tokenizer is "qwen35" when its pattern counts the marks (\\p{M}) with the
    letters of a word, "qwen2" when it does not.
    """
    with open(tokenizer_json, "r", encoding="utf-8") as f:
        spec = json.load(f)
    vocab, added = spec["model"]["vocab"], spec["added_tokens"]
    tokens = [None] * (len(vocab) + len(added))
    types = [gguf.TokenType.NORMAL] * len(tokens)
    for text, index in vocab.items():
        tokens[index] = text
    for entry in added:
        if entry["normalized"] or entry["lstrip"] or entry["rstrip"] or entry["single_word"]:
            raise SystemExit("added token %s of %s does not match verbatim" % (entry["content"], tokenizer_json))
        tokens[entry["id"]] = entry["content"]
        types[entry["id"]] = gguf.TokenType.CONTROL if entry["special"] else gguf.TokenType.USER_DEFINED
    if None in tokens:
        raise SystemExit("token ids of %s are not contiguous" % tokenizer_json)
    merges = [m if isinstance(m, str) else " ".join(m) for m in spec["model"]["merges"]]
    pattern = spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    pre = "qwen35" if "\\p{M}" in pattern else "qwen2"

    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre(pre)
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    log(tag, "tokenizer: %d tokens (%d added), %d merges, pre %s" % (len(tokens), len(added), len(merges), pre))

# The vocal languages the DiT was trained with
DIT_LANGUAGES = (
    "en", "es", "pt", "ja", "fr", "ru", "ko", "de", "it", "tr", "id", "pl", "th", "hi", "sv", "vi", "ar", "he", "nl", "zh",
    "nb", "uk", "el", "tl", "fi", "hu", "cs", "hr", "da", "ca", "ro", "ms", "fa", "sr", "pa", "bn", "af", "ta", "az", "sk",
    "sw", "zu", "lv", "te", "bg", "lt", "kk", "is", "ur", "la",
)
LANGID_VERSION = "0.3.0"

def add_langid(w, tag):
    """The langid.py model of py3langid, restricted to DIT_LANGUAGES, as tensors for langid.h.

    langid.next [states, 256] is the byte automaton (uint16 stored as int16), langid.output
    holds the features each state emits, the range of a state given by langid.output_start,
    langid.weight [features, languages] and langid.prior [languages] are the naive Bayes
    tables in their native float32, langid.languages names the columns.
    """
    import lzma
    import pickle
    from importlib.metadata import version
    import py3langid.langid

    if version("py3langid") != LANGID_VERSION:
        raise SystemExit("py3langid %s is installed, the model of %s is needed" % (version("py3langid"), LANGID_VERSION))
    path = os.path.join(os.path.dirname(py3langid.langid.__file__), py3langid.langid.MODEL_FILE)
    with lzma.open(path) as f:
        weight, prior, classes, moves, outputs = pickle.load(f)
    missing = [code for code in DIT_LANGUAGES if code not in classes]
    if missing:
        raise SystemExit("the langid model lacks %s" % missing)
    columns = [i for i, code in enumerate(classes) if code in DIT_LANGUAGES]
    prior = np.array(prior)
    weight = np.array(weight).reshape(-1, len(prior))
    states = len(moves) // 256
    starts = np.zeros(states + 1, dtype=np.int32)
    features = []
    for state in range(states):
        features.extend(outputs.get(state, ()))
        starts[state + 1] = len(features)

    w.add_array("langid.languages", [classes[i] for i in columns])
    w.add_tensor("langid.next", np.array(moves, dtype=np.uint16).reshape(states, 256).view(np.int16))
    w.add_tensor("langid.output_start", starts)
    w.add_tensor("langid.output", np.array(features, dtype=np.int16))
    w.add_tensor("langid.weight", np.ascontiguousarray(weight[:, columns]))
    w.add_tensor("langid.prior", np.ascontiguousarray(prior[columns]))
    log(tag, "langid: %d states, %d features, %d languages" % (states, weight.shape[0], len(columns)))

def convert_dit():
    """ACE-Music-V1-Flash/dit/ -> ACE-Music-V1-Flash-dit-BF16.gguf, native BF16, config json and BPE embedded."""
    model_dir = os.path.join(CHECKPOINT_DIR, COMPONENTS["dit"])
    out_path = os.path.join(OUTPUT_DIR, "ACE-Music-V1-Flash-dit-BF16.gguf")
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    w = gguf.GGUFWriter(out_path, arch="acemusic-dit")
    w.add_name("ACE Music V1 Flash DiT")
    w.add_string("acemusic-dit.config_json", json.dumps(cfg, separators=(",", ":")))
    add_bpe(w, os.path.join(model_dir, "tokenizer", "tokenizer.json"), "dit")
    add_langid(w, "dit")
    stream_native_tensors(w, model_dir, "dit")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    log("dit", "wrote %s (%.1f MB)" % (out_path, os.path.getsize(out_path) / 1e6))

def convert_lm():
    """ACE-Music-V1-Flash/lm/ -> ACE-Music-V1-Flash-lm-BF16.gguf, native BF16, config jsons and BPE embedded."""
    model_dir = os.path.join(CHECKPOINT_DIR, COMPONENTS["lm"])
    loop_dir = os.path.join(model_dir, "loop")
    out_path = os.path.join(OUTPUT_DIR, "ACE-Music-V1-Flash-lm-BF16.gguf")
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    with open(os.path.join(loop_dir, "config.json"), "r", encoding="utf-8") as f:
        loop_cfg = json.load(f)

    w = gguf.GGUFWriter(out_path, arch="acemusic-lm")
    w.add_name("ACE Music V1 Flash language model")
    w.add_string("acemusic-lm.config_json", json.dumps(cfg, separators=(",", ":")))
    w.add_string("acemusic-lm.loop_json", json.dumps(loop_cfg, separators=(",", ":")))
    add_bpe(w, os.path.join(model_dir, "tokenizer.json"), "lm")
    stream_native_tensors(w, model_dir, "lm")
    stream_native_tensors(w, loop_dir, "lm", rename=lambda name: "loop." + name)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    log("lm", "wrote %s (%.1f MB)" % (out_path, os.path.getsize(out_path) / 1e6))

def transcriber_tokenizer_json(model_dir, cfg):
    """Instantiate the checkpoint tokenizer and dump the tables the C++ reads:
    the token ranges, and the label lists of the classes that are not a plain
    index (prompts, structures, chords, duration bins)."""
    sys.path.insert(0, os.path.dirname(model_dir))
    import importlib
    module = importlib.import_module(os.path.basename(model_dir) + ".tokenization_sheetsage2")
    t = module.SheetSage2Tokenizer(cfg["input_audio_length"], cfg["time_hz"], cfg["tokenizer_schema_version"],
                                   expected_fingerprint=cfg["tokenizer_fingerprint"])
    ranges = {}
    for kind in ("prompt", "subbeat_shift", "time", "meter", "eighth_position", "structure", "key",
                 "majmin_chord", "full_chord", "pitch", "duration"):
        ranges[kind] = [getattr(t, kind + "_token_start"), getattr(t, kind + "_token_end")]
    if t.appended_token_blocks:
        raise SystemExit("appended token blocks are not handled")
    # The ABC spelling of every chord and key label, so the C++ carries no
    # pitch spelling logic: the notation module of the checkpoint decides
    notation = importlib.import_module(os.path.basename(model_dir) + ".notation_sheetsage2")
    chord_abc = [notation.chord_symbol_to_abc(label) or "" for label in t.full_chord_labels]
    key_labels = ["%s:%s" % (module.CHROMATIC_SHARPS[i % 12], "minor" if i >= 12 else "major") for i in range(24)]
    key_abc = [notation.key_symbol_to_abc(label) for label in key_labels]
    table = {
        "n_tokens": t.n_tokens,
        "fingerprint": t.vocab_fingerprint,
        "pad": t.pad_token, "sos": t.sos_token, "eos": t.eos_token, "out": t.out_token,
        "ranges": ranges,
        "prompts": list(t.prompt_names),
        "meters": [list(m) for m in t.meter_pairs],
        "structures": list(t.structure_labels),
        "majmin_chords": list(t.majmin_chord_labels),
        "full_chords": list(t.full_chord_labels),
        "full_chords_abc": chord_abc,
        "keys": key_labels,
        "keys_abc": key_abc,
        "duration_templates": [int(x) for x in t.duration_templates],
        "duration_boundaries": [float(x) for x in t.duration_boundaries],
    }
    return json.dumps(table, separators=(",", ":")), t.n_tokens

def convert_mert():
    """MERT-v2-FullSong/ -> MERT-v2-FullSong-F32.gguf"""
    model_dir = os.path.join(CHECKPOINT_DIR, COMPONENTS["mert"])
    out_path = os.path.join(OUTPUT_DIR, "MERT-v2-FullSong-F32.gguf")
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    w = gguf.GGUFWriter(out_path, arch="mert2")
    w.add_name("MERT-v2-FullSong music audio encoder")
    w.add_string("mert2.config_json", json.dumps(cfg, separators=(",", ":")))
    stream_native_tensors(w, model_dir, "mert")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    log("mert", "wrote %s (%.1f MB)" % (out_path, os.path.getsize(out_path) / 1e6))

def convert_transcriber():
    """SheetSage2/ -> SheetSage2-F32.gguf"""
    model_dir = os.path.join(CHECKPOINT_DIR, COMPONENTS["transcriber"])
    out_path = os.path.join(OUTPUT_DIR, "SheetSage2-F32.gguf")
    with open(os.path.join(model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)

    w = gguf.GGUFWriter(out_path, arch="sheetsage2")
    w.add_name("SheetSage2 audio to score transcriber head on MERT-v2-FullSong")
    w.add_string("sheetsage2.config_json", json.dumps(cfg, separators=(",", ":")))
    tokenizer_json, n_tokens = transcriber_tokenizer_json(model_dir, cfg)
    if n_tokens != cfg["vocab_size"]:
        raise SystemExit("tokenizer has %d tokens, config says %d" % (n_tokens, cfg["vocab_size"]))
    w.add_string("sheetsage2.tokenizer_json", tokenizer_json)
    log("transcriber", "tokenizer: %d tokens" % n_tokens)
    stream_native_tensors(w, model_dir, "transcriber")

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    log("transcriber", "wrote %s (%.1f MB)" % (out_path, os.path.getsize(out_path) / 1e6))

def convert(component):
    if component == "decoder":
        convert_decoder()
        return
    if component == "dit":
        convert_dit()
        return
    if component == "lm":
        convert_lm()
        return
    if component == "encoder":
        convert_encoder()
        return
    if component == "tokenizer":
        convert_tokenizer()
        return
    if component == "mert":
        convert_mert()
        return
    if component == "transcriber":
        convert_transcriber()
        return

def main():
    if not os.path.isdir(CHECKPOINT_DIR):
        log("GGUF", "checkpoints/ not found")
        return 1

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    native = {"decoder": "F32", "dit": "BF16", "lm": "BF16", "encoder": "BF16", "tokenizer": "F32", "mert": "F32",
              "transcriber": "F32"}
    converted = 0
    for comp in COMPONENTS:
        output_path = os.path.join(OUTPUT_DIR, "%s-%s.gguf" % (COMPONENTS[comp].replace("/", "-"), native[comp]))
        if os.path.exists(output_path):
            log("GGUF", "skip %s: %s exists" % (comp, os.path.basename(output_path)))
            converted += 1
            continue
        convert(comp)
        converted += 1

    log("GGUF", "done: %d model(s) in %s" % (converted, OUTPUT_DIR))
    return 0

if __name__ == "__main__":
    sys.exit(main())
