# fox.glb — Included test asset

3D model included in the `pysubmark` package for immediate testing on a
real-world mesh (non-watertight, 1998 vertices, 666 faces).

## Attribution

- **Model**: fox.glb
- **Creator**: @furwaz — https://github.com/FurWaz
- **License**: No external redistribution rights. The model is bundled in
  the `pysubmark` wheel solely so users can test the watermarking pipeline
  on a real asset out of the box. It may not be extracted and redistributed
  independently.

## Usage

```python
from pathlib import Path
import submark

fox = Path(submark.__file__).parent / "assets" / "fox.glb"
key = submark.derive_asset_key(b"my-master-secret", "my-owner")
out = submark.embed_glb_file(fox, "fox_watermarked.glb", key)
# ... detect with identify_glb_file(...)
```