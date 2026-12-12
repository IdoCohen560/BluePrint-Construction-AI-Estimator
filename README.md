<div align="center">

# BluePrint Construction AI Estimator

**Upload construction drawings, get a wall takeoff and a priced material list.** BluePrint finds walls with computer vision, reads each sheet's drawing scale from the title block, and ranks one material per trade with tree-based models.

![Python](https://img.shields.io/badge/python-3.10+-3776ab?style=flat-square&logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/vision-OpenCV-5c3ee8?style=flat-square&logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-f7931e?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit_%2B_Flask-c2410c?style=flat-square&logo=streamlit&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-3da638?style=flat-square)

<br>

<img src="docs/media/results.png" alt="BluePrint results for the bundled sample: scale read as 1/4 inch = 1 foot, detected walls drawn in green over the plan, and one suggested material per trade" width="760" />

<sub>Real run on the bundled <code>data/blueprints/sample_floor_plan.pdf</code> with <code>data/materials/materials_sample.csv</code>.</sub>

</div>

---

Built for **CSUN Introduction to Machine Learning (Fall 2026)** by Ido Cohen & Sannia Jean. Estimators spend hours measuring walls by hand on plan sets; BluePrint automates the first pass so a person reviews numbers instead of producing them.

## Features

- **Wall detection** on PDF, PNG, and JPG sheets (DXF and vector JSON are read as line geometry, not image-detected): Canny + Hough line extraction, a wall graph, and an in-image Random Forest that filters non-wall lines using pseudo-labels
- **Automatic scale per sheet**: regex over PDF text (`1/4" = 1'-0"` style notes), Tesseract OCR on title-block crops for scans, then documented defaults, each with a confidence score
- **Material ranking**: a Random Forest predicts which catalog SKU matches the job, one per trade, with a rough cost per line priced from the takeoff: LF items by length, area items by wall area, sheet goods by sheets needed. Volume and count units (concrete by the cy, fixtures by the each) show "quantity needed" instead of a price, since walls alone give no volume or count (the Decision Tree vs Random Forest comparison runs in `run_demo.py` and the notebooks)
- **Batch uploads**: many files at once and ZIP archives (both UIs), whole folders (Flask UI), and a per-sheet "include in bid" toggle (Streamlit)
- **Exports**: an Excel estimate (both UIs); high-res wall overlays (PNG/PDF) and a populated bid spreadsheet (Streamlit)
- **Optional Claude vision filter**: with `ANTHROPIC_API_KEY` set, a vision model labels each sheet and crops to the building before takeoff; without it the pipeline runs unchanged

## Quick start

Requires **Python 3.10+**.

```bash
git clone https://github.com/IdoCohen560/BluePrint-Construction-AI-Estimator.git
cd BluePrint-Construction-AI-Estimator
python3 -m venv .venv          # Windows: py -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -U pip
pip install -e . -r requirements.txt
python -m streamlit run app.py
```

Open **http://127.0.0.1:8501**, upload `data/materials/materials_sample.csv` as the catalog, then `data/blueprints/sample_floor_plan.pdf` as a drawing, and click **Run analysis on all files**.

No browser? `python run_demo.py` runs ingest, wall detection, scale, the tree models, and a cost roll-up in the terminal.

## How it works

```
upload (PDF / image / DXF / ZIP / folder)
  -> ingest: rasterize or read vectors            ingest_raster.py, ingest_vector.py
  -> sheet hint + building crop                   sheet_classifier.py, building_isolator.py, vision_llm_filter.py
  -> wall detection: Hough + wall graph + RF      wall_detector.py, wall_graph_cv.py, wall_ml.py
  -> scale: PDF text / OCR / defaults             scale_inference.py
  -> quantities: linear ft, wall area             scale_qty.py
  -> material match: Decision Tree vs RF          train_trees.py, web_core.rank_materials_multi_trade
  -> cost roll-up + Excel / bid export            cost.py, bid_writer.py
```

Both UIs (`app.py` for Streamlit, `web_flask.py` for Flask) call the same batch API, `web_core.run_project`. The server only reads the bytes you upload; it never browses folders on disk.

## Known limitations

- Wall detection traces the outline of thick walls on both faces and can miss thin partitions. On the bundled sample it reports **202 LF against 139 LF actual**, so treat totals as a first pass for review, not a final bid.
- The material models predict **match / no match** against your catalog. Prices come from the catalog CSV, not from the model.

## Web apps

Both apps only read the files you upload (bytes in the request) — they do **not** browse folders on disk.

**Streamlit** — multi-select + ZIP upload:

```bash
pip install streamlit
python -m streamlit run app.py
```

Open **http://127.0.0.1:8501** (use `127.0.0.1`, not `localhost`, if you hit connection errors). Upload a materials catalog first (CSV, DOCX, or PDF), then many drawings at once (PDF, PNG, JPG, JSON, DXF) or `.zip` archives; ceiling height is in the sidebar. [`.streamlit/config.toml`](.streamlit/config.toml) sets headless mode, an 80 MB upload limit, and the app theme. Files over 60 MB are rejected during processing (`BPE_MAX_PDF_MB` raises it).

**Flask** — folder + multi-file + ZIP upload:

```bash
pip install flask
python web_flask.py
```

Open **http://127.0.0.1:8765** and use **Pick a folder** (Chromium / Edge / Safari send each file with its relative path) — useful because Streamlit's uploader cannot take a whole directory. Both apps share the same batch API (`web_core.run_project`). On Windows, `START_STREAMLIT.cmd` / `START_FLASK.cmd` keep a terminal window open for you.

### Optional: Tesseract OCR

OCR reads scale from title blocks on scanned drawings. Install [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) and put it on your `PATH`. If it's missing, the app skips the OCR branch and falls back to PDF text or defaults, with lower confidence shown in the UI.

## Notebooks

```bash
pip install notebook
jupyter notebook notebooks
```

Run them in order: `01_ingest_synthetic` (ingest), `02_wall_graph` (Hough wall graph + RF patch model), `03_scale_quantities` (scale and linear feet), `04_materials_trees` (Decision Tree vs Random Forest, cost roll-up), `05_future_algorithms` (KNN / neural-net placeholder). Notebooks are committed **without heavy execution outputs** so diffs stay small — re-run locally for full results.

## Assumptions

- Default ceiling height for rough wall area (e.g. drywall) is **8 ft** unless overridden.
- Scale in the web apps is inferred per file; notebooks and `run_demo.py` may set `ScaleConfig` explicitly for teaching.
- Material unit costs come from the CSV; the models predict match, not price.

## Tech stack

| Layer | Tools |
|-------|-------|
| ML | scikit-learn (Decision Tree, Random Forest) |
| Computer vision | OpenCV (Hough lines), shapely |
| Ingest | PyMuPDF, pypdf, pdfplumber (PDF), ezdxf (DXF), pytesseract (OCR) |
| Web | Streamlit, Flask |
| Data / notebooks | NumPy, pandas, matplotlib, seaborn, Jupyter |
| Optional vision filter | Anthropic SDK (Claude), enabled by `ANTHROPIC_API_KEY` |
| Export | openpyxl (Excel), python-docx |

## Project structure

```
BluePrint-Construction-AI-Estimator/
├── src/blueprint_estimator/   # Ingest, wall detection, scale, trees, cost
├── notebooks/                 # 01–05 ordered ML pipeline
├── app.py                     # Streamlit web app
├── web_flask.py / web_core.py # Flask app + shared batch API
├── run_demo.py                # Terminal end-to-end demo
├── scripts/                   # Training, calibration, validation
├── data/                      # Sample drawing, labels, materials CSV
├── docs/media/                # README screenshots
└── pyproject.toml
```

## License

MIT — see [`LICENSE`](LICENSE).
