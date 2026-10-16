# Cerebra on VS Code

Everything that used to run in Colab now runs on your own machine. Nothing needs Google Drive or Colab any more.

## 1. What you need installed

- Python 3.10, 3.11 or 3.12 (3.13 is too new for some of the packages)
- VS Code with the **Python** extension
- Optional: an NVIDIA GPU. Without one the model runs on the CPU, which is slower but fine for single patients.

## 2. Open the project and make a virtual environment

Open the `cerebra` folder in VS Code (File > Open Folder), then open a terminal (Ctrl+`) and run:

```
python -m venv .venv
```

Activate it:

- Windows PowerShell: `.venv\Scripts\Activate.ps1`
- Windows cmd: `.venv\Scripts\activate.bat`
- macOS / Linux: `source .venv/bin/activate`

Then press Ctrl+Shift+P, choose **Python: Select Interpreter**, and pick the one inside `.venv`.

## 3. Install the packages

Install PyTorch first, because the right command depends on your machine. Use the selector at https://pytorch.org/get-started/locally/ , or:

- No NVIDIA GPU: `pip install torch`
- NVIDIA GPU: `pip install torch --index-url https://download.pytorch.org/whl/cu124`

Then the rest:

```
pip install -r requirements.txt
```

## 4. Put your files in the `data` folder

Download these from the Google Drive folder "BE Project" (the one Juhi shared) and arrange them like this:

```
cerebra/
  data/
    best_brats_ssa.pt          <- the trained checkpoint
    medical_documents/         <- your guideline PDFs
    BraTS-Africa/
      <category folder>/
        <patient folder>/      e.g. BraTS-SSA-00204-000
          ...-t1n.nii.gz  ...-t1c.nii.gz  ...-t2w.nii.gz  ...-t2f.nii.gz  ...-seg.nii.gz
```

Notes:

- On Colab your checkpoint was called `best_brats_ssa (1).pt` (Drive added the "(1)"). Either rename it to `best_brats_ssa.pt`, or leave it and type the real name in the app sidebar under Paths.
- You do not need the whole dataset to start. Copy a handful of patient folders, keeping the `BraTS-Africa/<category>/<patient>` structure. The patient list in the app is built from whatever is there.
- Do not copy `inference_results`, `chunks_v2.json` or `chunk_embeddings_v2.npz` from Drive. They are rebuilt on the first run.
- If you keep the data somewhere else, set `CEREBRA_BASE_DIR` in `.env` (next step) to that folder.

## 5. Add your Gemini API key

Copy `.env.example` to `.env` and paste your key after `GEMINI_API_KEY=`. You can get a key from Google AI Studio. You can also just type it into the app sidebar each time.

## 6. Check the setup

```
python check_setup.py
```

It lists what is in place and what is still missing.

## 7. Start the app

```
streamlit run app.py
```

or press F5 in VS Code and choose **Cerebra (Streamlit)**. The browser opens on http://localhost:8501.

Pick a patient in the sidebar, open **Run**, choose **Full pipeline**, and press Run. When it finishes, the result headline appears under the button, and the Scan viewer, Metrics, Report and Evidence tabs fill in. The Report tab has the download buttons.

The first run is the slowest: it downloads a small embedding model (about 90 MB) from Hugging Face and builds the guideline index. Later runs reuse both.

## One thing that changed from your Colab notebook

The Colab inference normalised the image and then cropped it. Training does it the other way round: crop first, then normalise. After normalisation the background-adjacent brain voxels are negative, so the crop step would have trimmed the brain down to its brighter half, and the model would have seen a different view of the scan than it was trained on. `pipeline.py` now uses the training order exactly (including `allow_smaller=True`), so segmentations may look different, and should be better, than your old Colab results. Re-run old patients with "Re-run the model even if outputs exist" ticked.

## Optional: retraining

`train_brats_ssa.py` is Juhi's script with its syntax errors fixed (`_name_`, an indentation slip). The training logic is unchanged.

```
python train_brats_ssa.py --root data/BraTS-Africa --epochs 30
```

It writes `data/best_brats_ssa.pt`. On a CPU, 30 epochs will take a very long time, so keep using her checkpoint unless you have a GPU.

## Optional: scanned PDFs

Only needed if a guideline PDF is a scan with no selectable text. Install the Tesseract and Poppler programs, then `pip install pytesseract pdf2image`. Without them, scanned pages are skipped and the log says so.

## Troubleshooting

- **Checkpoint does not match the SegResNet**: the checkpoint is not the one from `train_brats_ssa.py`. Run `check_setup.py` to see the model settings it reads from the file.
- **Patient list is empty**: the folders must be `data/BraTS-Africa/<category>/<patient>`. You can also type a patient folder in the sidebar under Paths, "Patient folder override".
- **Gemini 429 or 503 errors**: the free tier is rate limited. The pipeline retries on its own; wait a minute and run again.
- **Slow on CPU**: expected. Segmentation takes under a minute per patient; most of the time goes to the first-run downloads and the Gemini calls.
