# gen-ImageEnhancer

A Windows desktop app that upscales **icons, emblems, sprites and simple game items** (not photos).
Open or drop an image; the app detects what kind of image it is, picks the best engine, and shows a
before/after comparison. Save the result as PNG, a multi-size Windows `.ico`, WebP or JPG.

![icon](assets/app.png)

## Engines

| Engine | Best for | How |
|---|---|---|
| **AI upscaler** | Shaded items, blurry or JPEG-damaged icons | Real-ESRGAN anime / general models via PyTorch + [spandrel](https://github.com/chaiNNer-org/spandrel), on the NVIDIA GPU (CUDA, half precision) or the CPU |
| **Pixel art** | Sprites | Scale2x / Scale3x (smooths staircase diagonals, keeps the exact palette) or crisp nearest-neighbour |
| **Vectorize** | Flat logos and emblems | Traces the image into shapes with [vtracer](https://github.com/visioncortex/vtracer) and redraws them at the new size: razor-sharp edges |
| **Classic** | Fallback / reference | Lanczos + unsharp mask |

**Auto-detect** classifies the image as pixel art, flat icon/logo or shaded item, spots JPEG
damage, and recognises pixel art that was already blown up with nearest-neighbour (it is reduced to
its real pixel size first). The suggested engine is marked with a star; you can always pick another.

**Flatten colors** (ticked automatically for flat logos): JPEG stores color at half resolution,
which leaves pink/green fringes and tints along edges that upscalers keep. This step finds the
logo's few real colors and snaps every pixel to the nearest blend of two of them, so edges stay
smooth but fringes disappear.

Transparency is kept: transparent areas are filled with the edge colors before upscaling (no dark
halos), and the alpha channel is upscaled separately.

## Remove background

After enhancing, tick **Remove background** (Ctrl+B) under ENHANCE. The app picks the method itself
and says which one it used:

- **Plain-color background** (e.g. a logo saved on white): removed by color, instantly. Only the
  background connected to the image border goes, so same-colored details inside the icon (eyes,
  highlights, the hole in an "O") stay. Edges stay smooth, and the old background tint is removed
  from edge pixels so the icon looks clean on any color.
- **Busy background**, or a border that is already transparent: cut out by the AI model
  [BiRefNet](https://github.com/ZhengPeng7/BiRefNet) (ONNX Runtime, on the GPU when available; the
  first run loads the model for a few seconds).

Untick the box to get the background back; **Save as** saves what is shown. While the box is ticked,
ENHANCE removes the background again from the new result. Saving as JPG (no transparency) asks
whether to save as PNG instead; as JPG the removed background becomes white.

## Install

Windows: double-click **`Install.bat`**. It creates `venv`, installs the requirements (about 3 GB,
mostly PyTorch with CUDA), asks for the settings, downloads the AI models (about 1 GB, mostly the background-removal model) and creates
the **`gen-ImageEnhancer.lnk`** shortcut. Copy that shortcut to your Desktop or Start menu.

To remove the shortcut: `Install.bat --uninstall`.

Linux (Ubuntu/Debian): run **`./install.sh`** from the project folder as your normal user, not with sudo.
It does the same setup, but creates no shortcut; start the app with `venv/bin/python main.py`.

Manual setup, if you prefer:

```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python core\models.py          # downloads the AI models into models\
python main.py
```

## Use

- **Open** (Ctrl+O), **drag and drop** an image, or **paste** one (Ctrl+V). The first result appears straight away.
- Change the engine, model, size or JPEG cleanup, then **ENHANCE** (Ctrl+E).
- **Remove background** (Ctrl+B): see above.
- **Output size**: a scale factor (2x to 8x) or an exact size such as 256 x 256 (non-square images are padded with transparency).
- **Compare**: *Slider* (drag the red divider) or *Side by side*. Mouse wheel zooms, drag pans, double-click fits, `1` shows actual pixels.
- **Save as** (Ctrl+S) in the chosen format. `.ico` files contain 16, 24, 32, 48, 64, 128 and 256 px.

## Settings (`conf.env`)

Written by the installer; see `conf.env.example`.

| Key | Default | Meaning |
|---|---|---|
| `DEVICE` | `auto` | `auto`, `cuda` or `cpu` |
| `USE_FP16` | `true` | Half precision on the GPU (faster, less memory) |
| `TILE_SIZE` | `512` | Large images are processed in tiles of this many pixels (0 = never tile) |
| `MODELS_DIR` | `models` | Where the AI models are stored |
| `DEFAULT_OUTPUT_DIR` | *(empty)* | Folder the Save dialog opens in; empty = the last folder you saved to, else next to the original |
| `DEFAULT_SCALE` | `4` | Scale selected at startup |

Logs are written to `logs/YYYY-MM-DD.log`.

## Tests

```
venv\Scripts\python -m pytest
```

## Limitations

- Made for graphics, not photographs: the AI models are trained on illustrations.
- PyTorch is pinned to **2.14.1 (CUDA 13.0)** on purpose. With Windows **Smart App Control** on,
  brand-new PyTorch releases are blocked until they build up a reputation (2.16 was blocked).
  If PyTorch is blocked, the AI engine shows as unavailable and the other engines still work.
  For the same reason `scipy` is pinned to 1.17.1 (1.18.1 was blocked).
- Background removal keeps background-colored areas enclosed by the icon; the AI cut-out squeezes
  the image to 1024 x 1024 for the model, so very thin details may get soft edges.
- Vectorize loses gradients and soft shading; use it for flat artwork.
- Output is limited to 16384 px per side.

## License

MIT, see [LICENSE](LICENSE).
