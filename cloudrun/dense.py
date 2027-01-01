"""The ``SourceManifest`` of a decoded dense folder (PLAN.md P6, amendment A2).

Replaces the retired ``hf32_run.ProductionStages.dense_source`` (``hf32_run.py:1441-1486`` at
``276daef``). The profile takes the place of the hard-coded 707 tensors and ``MODEL_REVISION``:
the entries must name exactly the profile's tensors with the profile's shapes and roles. Every
``.safetensors`` file in the folder must hold exactly one expected tensor; each tensor is read
through ``hf32_source.inspect_safetensor`` bound to the file's inventory SHA-256, its digest must
equal the entry's ``decoded_sha256``, and the streamed state anchor of all of them must equal the
validated anchor. Other files (the Magnitude decoder's index and copied assets) are inventoried
but not read as tensors. Both decoder layouts are accepted: ``NNN.safetensors`` with an index
and assets (``hf32_decoder``) and ``NNNN.safetensors`` alone (``hf32_hqq_decoder``).

The dense folder is job-local and never published. Imports no torch and no transformers.
"""

from __future__ import annotations

import struct
from pathlib import Path

from quantlab import hf32_contract as C
from quantlab.hf32_contract import HF32Error, Profile, TensorSpec
from quantlab.hf32_source import SourceManifest, SourceTensor, inspect_safetensor


def dense_source(root: Path, entries: object, anchor: str, *, profile: Profile) -> SourceManifest:
    """Build and check the dense folder's tensor descriptors; return them with the anchor.

    ``entries`` is the package manifest's ``tensors`` list (JSON values); ``anchor`` is the
    validated decoded anchor. Raises ``HF32Error``: ``package`` for a missing, extra, duplicate
    or wrongly shaped tensor; ``reconstruction`` for a tensor digest that differs from its
    ``decoded_sha256``; ``state_anchor`` for an anchor mismatch.
    """
    specs = profile.tensor_specs()
    known = C.inventory_regular_files(root)
    wanted: dict[str, dict[str, object]] = {}
    for value in C.sequence(entries, len(specs)):
        entry = C.object_fields(value)
        name = C.relative_path(entry["name"])
        if name in wanted:
            raise HF32Error(check=C.Check.PACKAGE)
        wanted[name] = entry
    if set(wanted) != set(specs):
        raise HF32Error(check=C.Check.PACKAGE)
    tensors: list[SourceTensor] = []
    for row in known:
        if not row.path.endswith(".safetensors"):
            continue
        path = root / row.path
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if not 0 < length <= C.MAX_SOURCE_HEADER_BYTES:
                raise HF32Error(check=C.Check.SOURCE_HEADER)
            header = C.read_json(stream.read(length), limit=C.MAX_SOURCE_HEADER_BYTES)
        names = set(header) - {"__metadata__"}
        if len(names) != 1 or not names <= set(wanted):
            raise HF32Error(check=C.Check.PACKAGE)
        name = names.pop()
        entry = wanted[name]
        shape = tuple(C.uint(item) for item in C.sequence(entry["shape"], 8))
        role = entry["role"]
        if role is not None and type(role) is not str:
            raise HF32Error(check=C.Check.PACKAGE)
        if (shape, role) != (specs[name].shape, specs[name].role):
            raise HF32Error(check=C.Check.PACKAGE, tensor_name=name)
        found = inspect_safetensor(path, {name: TensorSpec(shape, role)}, file_sha256=row.sha256)
        if len(found) != 1 or found[0].sha256 != entry["decoded_sha256"]:
            raise HF32Error(check=C.Check.RECONSTRUCTION, tensor_name=name)
        tensors.extend(found)
    if len(tensors) != len(wanted) or len({t.name for t in tensors}) != len(wanted):
        raise HF32Error(check=C.Check.PACKAGE)
    tensors.sort(key=lambda tensor: tensor.name.encode())
    actual = C.streamed_state_anchor((t.name, t.shape, t.blocks()) for t in tensors)
    if actual != anchor:
        raise HF32Error(check=C.Check.STATE_ANCHOR)
    return SourceManifest(root, profile.revision, known, tuple(tensors), actual)
