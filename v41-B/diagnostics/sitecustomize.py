"""Prefill-only diagnostic for the warmup. Never retain tensor objects."""
import functools
import importlib.machinery as mach
import json
import os
from pathlib import Path
import sys

MODULE = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector"


def attach(cls, dest, steps=12):
    original = {name: getattr(cls, name) for name in
                ("save_kv_layer", "wait_for_save", "_submit_available_layers")}
    state = {"step": 0, "hook": None}
    rows = []

    @functools.wraps(original["_submit_available_layers"])
    def submit(self, *args, **kwargs):
        n = len(self._pending_sends)
        result = original["_submit_available_layers"](self, *args, **kwargs)
        if state["hook"] is not None:
            for batch, _ in self._pending_sends[n:]:
                rows.append([state["step"], state["hook"],
                             [[x.kv_cache_name, x.blocks.end_tokens, len(x.blocks.source)]
                              for x in batch]])
        return result

    @functools.wraps(original["save_kv_layer"])
    def save(self, layer_name, *args, **kwargs):
        state["hook"] = layer_name
        try:
            return original["save_kv_layer"](self, layer_name, *args, **kwargs)
        finally:
            state["hook"] = None

    @functools.wraps(original["wait_for_save"])
    def end(self, *args, **kwargs):
        active = self._layerwise and self.is_kv_producer and bool(self.prefilling_transfer_ids)
        state["hook"] = "tail"
        try:
            result = original["wait_for_save"](self, *args, **kwargs)
        finally:
            state["hook"] = None
        if active:
            state["step"] += 1
            if state["step"] == steps:
                for name, impl in original.items():
                    setattr(cls, name, impl)
                data = dict(rank=int(self.tp_rank), steps=steps, batches=rows,
                            detached=all(getattr(cls, k) is v for k, v in original.items()))
                (dest / f"rank-{self.tp_rank}-{os.getpid()}.json").write_text(json.dumps(data))
        return result

    cls._submit_available_layers = submit
    cls.save_kv_layer = save
    cls.wait_for_save = end


class Loader(mach.SourceFileLoader):
    def exec_module(self, module):
        super().exec_module(module)
        attach(module.MooncakeConnectorWorker, Path(os.environ["V41_WARMUP_LOG"]))
        sys.meta_path.remove(Finder)


class Finder:
    @staticmethod
    def find_spec(fullname, path, target=None):
        if fullname == MODULE:
            spec = mach.PathFinder.find_spec(fullname, path)
            if spec and isinstance(spec.loader, mach.SourceFileLoader):
                spec.loader = Loader(fullname, spec.origin)
                return spec


if os.getenv("V41_WARMUP_LOG"):
    sys.meta_path.insert(0, Finder)
