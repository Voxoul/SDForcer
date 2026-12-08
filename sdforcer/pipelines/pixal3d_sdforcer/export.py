"""GLB export with lossless textures."""
import trimesh


def export_glb(glb: trimesh.Trimesh, path: str, texture_format: str = 'webp') -> None:
    """
    Export a textured mesh. texture_format: 'webp' (lossless WebP, EXT_texture_webp), 'png' (lossless, core glTF) or
    'webp_lossy' (trimesh's WebP at quality 80).
    """
    if texture_format == 'png':
        glb.export(path)
    elif texture_format == 'webp_lossy':
        glb.export(path, extension_webp=True)
    elif texture_format == 'webp':
        import trimesh.exchange.gltf as gltf
        from trimesh import util
        original = gltf._append_image

        def append_lossless(img, tree, buffer_items, extension_webp):
            if not hasattr(img, "format"):
                return None
            with util.BytesIO() as f:
                img.save(f, format="WEBP", lossless=True, quality=0, method=0, exact=True)   # fastest lossless (same pixels); exact: keep RGB under alpha 0
                f.seek(0)
                data = f.read()
            index = gltf._buffer_append(buffer_items, data)
            tree["images"].append({"bufferView": index, "mimeType": "image/webp"})
            return len(tree["images"]) - 1

        gltf._append_image = append_lossless
        try:
            glb.export(path, extension_webp=True)
        finally:
            gltf._append_image = original
    else:
        raise ValueError(f'texture_format must be webp / png / webp_lossy, got {texture_format!r}')
