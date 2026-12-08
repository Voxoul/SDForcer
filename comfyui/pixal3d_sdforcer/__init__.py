"""
ComfyUI nodes of the Pixal3D-SDForcer image-to-3D pipeline.

Install: link this folder into `ComfyUI/custom_nodes/` and run ComfyUI in the environment of this repository.
The nodes call the same code as `inference.py`; `comfyui/workflows/` holds the API workflows of the 1536 and 1024
cascades.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS']
