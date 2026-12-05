"""Read-only GGUF header parser.

Only metadata and tensor descriptors are read. Tensor payloads are never loaded,
so a 100 GB model takes milliseconds to profile. Type ids and quant sizes mirror
ggml-org/llama.cpp gguf-py/gguf/constants.py (GGUFValueType, GGMLQuantizationType,
GGML_QUANT_SIZES).
"""
from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

GGUF_MAGIC = 0x46554747
MAX_STRING = 32 * 1024 * 1024
MAX_ARRAY = 2_000_000
MAX_DIMS = 8
MAX_TENSORS = 2_000_000
MAX_KV = 200_000

VALUE_TYPES = {
    0: "UINT8", 1: "INT8", 2: "UINT16", 3: "INT16", 4: "UINT32",
    5: "INT32", 6: "FLOAT32", 7: "BOOL", 8: "STRING", 9: "ARRAY",
    10: "UINT64", 11: "INT64", 12: "FLOAT64",
}

SCALAR = {
    0: ("B", 1), 1: ("b", 1), 2: ("H", 2), 3: ("h", 2),
    4: ("I", 4), 5: ("i", 4), 6: ("f", 4), 7: ("?", 1),
    10: ("Q", 8), 11: ("q", 8), 12: ("d", 8),
}

# (block_size, type_size) per ggml quant type.
QUANT = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 40), 10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292), 16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17), 40: ("NVFP4", 32, 18),
    41: ("Q1_0", 32, 18), 42: ("Q2_0", 32, 18), 43: ("F8_E4M3", 1, 1),
}


class GGUFError(ValueError):
    pass


class _R:
    def __init__(self, fh):
        self.fh = fh

    def raw(self, size: int) -> bytes:
        b = self.fh.read(size)
        if len(b) != size:
            raise GGUFError("unexpected end of file")
        return b

    def scalar(self, vtype: int) -> Any:
        fmt, size = SCALAR[vtype]
        return struct.unpack("<" + fmt, self.raw(size))[0]

    def u32(self) -> int:
        return struct.unpack("<I", self.raw(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.raw(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > MAX_STRING:
            raise GGUFError("string too long: %d" % n)
        return self.raw(n).decode("utf-8", "replace")

    def value(self, vtype: int) -> Any:
        if vtype == 8:
            return self.string()
        if vtype == 9:
            elem = self.u32()
            count = self.u64()
            if count > MAX_ARRAY:
                raise GGUFError("array too long: %d" % count)
            if elem not in VALUE_TYPES or elem == 9:
                raise GGUFError("unsupported array element type: %d" % elem)
            return [self.value(elem) for _ in range(count)]
        if vtype not in SCALAR:
            raise GGUFError("unsupported value type: %d" % vtype)
        return self.scalar(vtype)


def _align(n: int, a: int) -> int:
    return ((n + a - 1) // a) * a if a > 0 else n


def _jsonable(meta: dict) -> dict:
    """Trim huge arrays (token lists) before storing into SQLite."""
    out = {}
    for k, v in meta.items():
        if isinstance(v, list) and len(v) > 64:
            out[k] = {"_trimmed": True, "total": len(v), "head": v[:64]}
        else:
            out[k] = v
    return out


def probe(path: str | Path) -> dict:
    p = Path(path)
    size = p.stat().st_size
    with p.open("rb") as fh:
        r = _R(fh)
        if r.u32() != GGUF_MAGIC:
            raise GGUFError("not a GGUF file (bad magic)")
        version = r.u32()
        if version not in (2, 3):
            raise GGUFError("unsupported GGUF version: %d" % version)
        n_tensors = r.u64()
        n_kv = r.u64()
        if n_tensors > MAX_TENSORS or n_kv > MAX_KV:
            raise GGUFError("implausible header counts")

        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = r.string()
            vtype = r.u32()
            meta[key] = r.value(vtype)

        tensors = []
        quant: dict[str, dict] = {}
        total_elements = 0
        total_est_bytes = 0
        for _ in range(n_tensors):
            name = r.string()
            n_dims = r.u32()
            if n_dims > MAX_DIMS:
                raise GGUFError("too many dims: %d" % n_dims)
            dims = [r.u64() for _ in range(n_dims)]
            type_id = r.u32()
            offset = r.u64()
            n_elements = 1
            for d in dims:
                n_elements *= d
            tname, block, tsize = QUANT.get(type_id, ("UNKNOWN_%d" % type_id, 32, 18))
            n_bytes = n_elements * tsize // block
            total_elements += n_elements
            total_est_bytes += n_bytes
            q = quant.setdefault(tname, {"tensors": 0, "bytes": 0, "elements": 0})
            q["tensors"] += 1
            q["bytes"] += n_bytes
            q["elements"] += n_elements
            tensors.append({
                "name": name, "dims": dims, "type": tname,
                "n_elements": n_elements, "bytes": n_bytes, "offset": offset,
            })
        header_end = fh.tell()

    alignment = meta.get("general.alignment", 32)
    try:
        alignment = int(alignment)
    except (TypeError, ValueError):
        alignment = 32
    data_offset = _align(header_end, alignment)
    arch = str(meta.get("general.architecture", "unknown"))

    def pick(*keys):
        for k in keys:
            if k in meta:
                return meta[k]
        return None

    summary = {
        "architecture": arch,
        "name": meta.get("general.name", p.stem),
        "file_type": meta.get("general.file_type"),
        "quantized_by": meta.get("general.quantized_by"),
        "size_label": meta.get("general.size_label"),
        "context_length": pick(arch + ".context_length", arch + ".train_context_length"),
        "embedding_length": pick(arch + ".embedding_length"),
        "block_count": pick(arch + ".block_count"),
        "feed_forward_length": pick(arch + ".feed_forward_length"),
        "expert_count": pick(arch + ".expert_count", arch + ".expert_used_count"),
        "head_count": pick(arch + ".attention.head_count"),
        "head_count_kv": pick(arch + ".attention.head_count_kv"),
        "rope_dimension_count": pick(arch + ".rope.dimension_count"),
        "pooling_type": meta.get(arch + ".pooling_type"),
    }

    return {
        "path": str(p.resolve()),
        "name": p.name,
        "size": size,
        "version": version,
        "n_tensors": n_tensors,
        "n_kv": n_kv,
        "n_params": total_elements,
        "bytes_est": total_est_bytes,
        "weight_bytes": max(0, size - data_offset),
        "data_offset": data_offset,
        "alignment": alignment,
        "quant": quant,
        "summary": summary,
        "metadata": _jsonable(meta),
        "tensors": tensors,
        "mtime": p.stat().st_mtime,
    }


def scan(paths: list[str]) -> list[dict]:
    """Accept files or directories. Directories are scanned recursively."""
    from .util import norm_path

    found: list[Path] = []
    for raw in paths:
        p = norm_path(raw)
        if p.is_file() and p.suffix.lower() == ".gguf":
            found.append(p)
        elif p.is_dir():
            found.extend(x for x in p.rglob("*.gguf") if x.is_file())
    out = []
    for p in dict.fromkeys(found):
        try:
            out.append(probe(p))
        except (GGUFError, OSError, struct.error) as e:
            out.append({"path": str(p.resolve()), "name": p.name,
                        "error": str(e), "size": p.stat().st_size})
    return out


def to_json(record: dict) -> str:
    return json.dumps(record, ensure_ascii=False, default=str)
