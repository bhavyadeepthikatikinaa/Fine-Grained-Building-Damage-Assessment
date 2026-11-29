# Hearthlight — fine-grained building damage & uncertainty atlas

A complete, local prototype: upload a photo → watch the detector and damage model work step by step →
get a tile-by-tile damage map **and** an uncertainty map → everything is saved to a local SQLite
database you can search and reopen any time.

## Run it in PyCharm (5 steps)

1. **Open the folder** `hearthlight` in PyCharm (File ▸ Open).
2. **Create the interpreter**: Settings ▸ Project ▸ Python Interpreter ▸ *Add Interpreter* ▸ *Virtualenv* (Python 3.9 – 3.12).
3. **Install the AI/ML tools**: open the *Terminal* tab in PyCharm and run
   ```
   pip install -r requirements.txt
   ```
   (`ultralytics` pulls in PyTorch, so this is a big download the first time.)
4. **Run** `app.py` (right-click ▸ *Run 'app'*). The first start downloads the tiny `yolov8n.pt` weights (~6 MB) once.
5. Open **http://127.0.0.1:5000** and drop in an image.

If YOLO can't load (offline, no torch…) the app still runs with OpenCV's built-in HOG people detector —
the pill in the top-right tells you which engine is active.

## What each AI / ML piece does

| Step | Tool | What it does |
|---|---|---|
| Find people & objects | **YOLOv8** (Ultralytics, PyTorch) — fallback: OpenCV HOG + SVM | Boxes + confidence for `person`, `car`, `truck`, … |
| Read tile features | **OpenCV + NumPy** | Per ~40 px tile: edges (Canny), cracks (black-hat morphology), roughness (Laplacian), orientation disorder (gradient-direction entropy), contrast, dark voids; vegetation mask (excess-green) |
| Score damage | weighted cues → sigmoid | Damage score 0–1 → No damage / Minor / Major / Destroyed |
| Steady the map | **scikit-learn k-means** + neighbour smoothing | Tiles with similar cues share a severity; cheap spatial prior |
| Uncertainty | **Monte-Carlo augmentation** + **SciPy** | 12 stress-tests (exposure, gamma, blur, noise, grid shift) → per-tile spread → class probabilities → predictive entropy |
| Link the two | tile lookup | Flags people standing in *Major/Destroyed* tiles ("at risk") and lists the most uncertain tiles for a human to check |

## Project layout

```
app.py                Flask server + API (upload, history search, open, delete)
db.py                 SQLite storage  → data/hearthlight.db  (images in data/uploads/)
ml/detector.py        YOLOv8 / HOG detector
ml/damage.py          tile features, damage scoring, k-means, Monte-Carlo uncertainty  ← tune constants here
ml/pipeline.py        glues detection + damage into one JSON result
templates/index.html  the page
static/css/stitch.css design tokens + base components (Stitch/Material-3 style)
static/css/app.css    layout + animations specific to this app
static/js/app.js      upload, simulation replay on canvas, archive + search
```

Open `data/hearthlight.db` in PyCharm's **Database** tool window (＋ ▸ Data Source ▸ SQLite) to browse the `analyses` table.

## The visual simulation

The animation is a replay of the *real* result, not a fake: a scan-line sweeps the photo while a reticle points at each
detected person/object as its box locks on → the tile grid lights up as features are read → damage colours wash in →
uncertainty (hatched = "needs a human look") fades in and out. **Skip** jumps to the end; **Replay simulation** runs it again.
Hover any tile or box for details, switch layers (Damage / Uncertainty / Photo only), and **Export PNG** saves the annotated image.

## Using your Stitch design

`static/css/stitch.css` is written in the token style Stitch exports (colour roles, radii, elevation, type).
To use your own Stitch project: change the `:root` variables to your palette, or paste the CSS exported from Stitch over the
base components, keeping the class names used in `templates/index.html` (`.btn`, `.card`, `.chip`, `.seg`, `.toggle` …).

## Search

The header search accepts several words and every word must match one of: title, file name, detected labels
(`person`, `car`…), severity label (`severe`, `moderate`…), date (`2026-09`), or `#id`. Example: `person severe`.

## Tuning and honest limits

* The damage scoring is **classical computer vision, not a model trained on labelled disaster imagery**.
  Constants at the top of `ml/damage.py` (`WEIGHTS`, `CENTER`, `SLOPE`, `CLASS_EDGES`) control calibration —
  adjust them on your own photos. Use it for triage and demonstration, not for real response decisions.
* YOLOv8's COCO weights find people/vehicles best in ground-level or low-altitude drone shots; on high satellite
  imagery objects are too small. Point `HEARTHLIGHT_WEIGHTS` at your own fine-tuned weights (e.g. `runs/detect/train/weights/best.pt`) to change that.
* Natural next step: fine-tune a segmentation model (U-Net / SegFormer) on the **xBD** dataset, replace `severity()` in
  `ml/damage.py` with its per-tile output, and keep the Monte-Carlo uncertainty + UI unchanged.
