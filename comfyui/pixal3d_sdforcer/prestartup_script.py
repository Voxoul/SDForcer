"""
Compatibility of recent ComfyUI versions with torch 2.6 (the version this repository is built for): comfy-kitchen
registers custom ops whose signatures use `list[int]` / `list[bool]`, which torch 2.6's schema inference only
accepts as `typing.List[...]`. While comfy-kitchen is imported, both spellings are accepted.
"""
import sys
from importlib.machinery import PathFinder
from importlib.metadata import version
from typing import List
from unittest.mock import patch


class _KitchenSchemaCompat:
    def find_spec(self, fullname, path, target=None):
        if fullname != "comfy_kitchen":
            return None
        sys.meta_path.remove(self)
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            return spec
        execute = spec.loader.exec_module

        def exec_module(module):
            from torch._library.infer_schema import SUPPORTED_PARAM_TYPES
            aliases = {list[t]: SUPPORTED_PARAM_TYPES[List[t]] for t in (int, bool)}
            with patch.dict(SUPPORTED_PARAM_TYPES, aliases):
                execute(module)

        spec.loader.exec_module = exec_module
        return spec


if version("torch").split(".")[:2] == ["2", "6"]:
    sys.meta_path.insert(0, _KitchenSchemaCompat())
