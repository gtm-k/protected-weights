"""Fresh-process tiny synthetic decoder harness; project imports are unavailable."""
from __future__ import annotations

import dataclasses
import importlib.abc
import importlib.util
import json
import socket
import sys
from pathlib import Path
from typing import NoReturn


def deny_network(*args: object, **kwargs: object) -> NoReturn:
    raise AssertionError("synthetic standalone decoder forbids network access")


for method in ("connect", "connect_ex", "sendto"):
    setattr(socket.socket, method, deny_network)
socket.create_connection = deny_network


class Unavailable(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname: str, path: object = None, target: object = None) -> None:
        if fullname.split(".")[0] in {"quantlab", "torch"}:
            raise ImportError("project and fitter unavailable in standalone test")


sys.meta_path.insert(0, Unavailable())
package, dense, expected = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
spec = importlib.util.spec_from_file_location("standalone_decoder", package / "hf32_decoder.py")
assert spec is not None and spec.loader is not None
decoder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(decoder)
# The production parser requires the profile's tensor list. A test-only profile keeps the
# 32B identity and takes only the tiny 707-tensor shapes, built from the exact sidecar's own
# Profile class after it was hash-loaded (cloud32-v2 P2a: decoders take the profile).
entries = json.loads((package / "manifest.json").read_bytes())["tensors"]
specs = {row["name"]: decoder.C.TensorSpec(tuple(row["shape"]), row["role"]) for row in entries}
tiny_profile_class = type("TinyProfile", (decoder.C.Profile,), {"tensor_specs": lambda self: specs})
base = decoder.C.QWEN3_32B
profile = tiny_profile_class(**dict(
    {field.name: getattr(base, field.name) for field in dataclasses.fields(base)},
    name="test-tiny"))
if sys.argv[4:] == ["--cli"]:
    decoder.C.profile_named = lambda name: profile if name == "test-tiny" else None
    sys.argv = [*sys.argv[:4], "test-tiny"]
    decoder.main()
    raise SystemExit(0)
anchor = decoder.decode(package, dense, expected, profile=profile)
isolated = not any(name == "quantlab" or name.startswith("quantlab.") or name == "torch"
                   for name in sys.modules)
assert isolated
print(json.dumps({"anchor": anchor, "isolated": isolated}))
