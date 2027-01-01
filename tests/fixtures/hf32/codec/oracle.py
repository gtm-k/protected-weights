"""Isolated exact-c32 synthetic oracle. Only pinned source AST is executed."""
import ast
import hashlib
import io
import json
import socket
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import NoReturn

import numpy as np
import torch
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent


def deny_network(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError("synthetic oracle forbids network access")


for method in ("connect", "connect_ex", "sendto"):
    setattr(socket.socket, method, deny_network)
socket.create_connection = deny_network

PINS = {
    "__init__.py": "49718bd7cd3b916de8e323df8ee1a5a3440f02829fef70fd59255d0f567000f7",
    "codebook.py": "485950896440f0e1014e7e5f263e017e0a41bf985ff6e9de048c67ee6aa658af",
    "codebook_numerics.py": "d2fc654e5189002098e41902e615eb721328a00015c3486da50a35ba6acc1707",
    "numerics.py": "cd572c7f2d542a618c0cc0610095d6faa001ae2f53f2cf24cf38df45dcf4a741",
    "codec.py": "fcd8a57852c120a7058abefc5fa10bbf63d00eb242208109686fa5de39fc5845",
}


def load(name: str, selected: list[str] | None = None,
         namespace: dict[str, object] | None = None) -> dict[str, object]:
    path = ROOT / ("historical_" + name)
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == PINS[name], "historical input changed"
    if namespace is None:
        namespace = {}
    if selected is None:
        code = compile(raw, str(path), "exec")
    else:
        tree = ast.parse(raw, str(path))
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef | ast.ClassDef)
                 and node.name in selected]
        assert {node.name for node in nodes} == set(selected)
        tree.body[:] = nodes
        code = compile(tree, str(path), "exec", flags=__import__("__future__").annotations.compiler_flag)
    exec(code, namespace)
    return namespace


# Read and bind all five exact files. Synthetic state only, no source checkout imports.
init = ModuleType("quantlab")
init.__path__ = []
sys.modules["quantlab"] = init
load("__init__.py", namespace=init.__dict__)
for filename in ("numerics.py", "codebook_numerics.py"):
    module = ModuleType("quantlab." + filename[:-3])
    sys.modules[module.__name__] = module
    load(filename, namespace=module.__dict__)
numerics = sys.modules["quantlab.codebook_numerics"]
ns = {"np": np, "NDArray": NDArray, "dataclass": dataclass, "field": field,
      "F64": NDArray[np.float64], "U16": NDArray[np.uint16], "BOOL": NDArray[np.bool_],
      "Record": dict, "BinaryIO": io.BytesIO, "io": io,
      "PilotError": init.PilotError, "ErrorCode": init.ErrorCode,
      "ErrorSection": init.ErrorSection}
load("codec.py", ["BitWriter"], ns)
load("codebook.py", ["_Statistics", "_verify_fit", "_verify_coefficients",
                     "_verify_expand", "_verify_round", "_Checked"], ns)
stats = ns["_Statistics"]()
tensors = {}
state = {}
for name, shape, role, raw in json.loads(Path(sys.argv[1]).read_bytes()):
    words = np.frombuffer(bytes.fromhex(raw), dtype="<u2").reshape(shape)
    if role is None:
        rebuilt = words.copy()
    else:
        fit = numerics.fit_groups(words.reshape(-1, 128), "uniform", selection="magnitude")
        checked = ns["_verify_fit"](words.reshape(-1, 128),
                                   ns["_verify_coefficients"]("uniform"), False,
                                   selection="magnitude")
        for key in ("mask", "codes", "words", "scales", "sse", "best_steps",
                    "invalid_repeats", "no_eligible", "all_zero"):
            assert getattr(fit, key).tobytes() == getattr(checked, key).tobytes(), key
        stats.add(fit.mask, fit.sse, fit.best_steps, fit.invalid_repeats, fit.no_eligible, fit.all_zero)
        codes, masks = ns["BitWriter"](3), ns["BitWriter"](1)
        codes.extend(fit.codes[~fit.mask])
        masks.extend(fit.mask.reshape(-1).astype(np.uint8))
        tensors[name] = {"codes": codes.finish().hex(), "mask": masks.finish().hex(),
                         "protected": words.reshape(-1, 128)[fit.mask].astype("<u2").tobytes().hex(),
                         "scales": fit.scales.astype("<f4").tobytes().hex(),
                         "groups": {key: getattr(fit, key).tobytes().hex()
                                    for key in ("mask", "codes", "words", "scales", "sse",
                                                "best_steps", "invalid_repeats", "no_eligible",
                                                "all_zero")}}
        rebuilt = fit.words.reshape(shape)
    state[name] = torch.from_numpy(rebuilt.copy()).view(torch.bfloat16)
print(json.dumps({"diagnostics": stats.record(), "anchor": init.state_digest(state),
                  "tensors": tensors}, sort_keys=True))
