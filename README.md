<h1 align="center">Phobetor</h1>

<p align="center">
  Finds and classifies what is in a sky image: stars, galaxies, quasars, nebulae and star clusters.<br>
  One of the three models of <b><a href="https://github.com/ufuksagcan927-star/LichSpec">LichSpec</a></b>.
</p>

<p align="center">
  <a href="https://ufuksagcan927-star.github.io/LichSpec/">Try it in the browser</a> ·
  <a href="model/README.md">Türkçe ayrıntılar</a> ·
  <a href="LICENSE">MIT licence</a>
</p>

---

LichSpec takes its names from the pulsar **Lich (PSR B1257+12)**, the first star found to host planets.
**Phobetor** is its outermost planet, PSR B1257+12 c (0.46 AU, 98 days). Its siblings are
[Poltergeist](https://github.com/ufuksagcan927-star/Poltergeist) (spectra → temperature, gravity, elements) and
[Draugr](https://github.com/ufuksagcan927-star/Draugr) (explains the results in plain language).

## What it does

Phobetor takes an image (FITS, or a JPG/PNG photo in the browser), finds every object in it and says what each
one is. For galaxies it also predicts properties: redshift, stellar mass, star formation rate, size, shape and the
Galaxy Zoo morphology votes. Each camera gets its own trained mode, because a Hubble frame, a Euclid frame and a
photographic sky survey plate look nothing alike.

**Every label comes from an official catalogue.** The code never invents, edits or fills in a label. A mode's
config file only chooses which catalogue classes are learned and which are ignored.

## Modes and results

All numbers are measured on test images the model never saw during training (separate sky regions), with the
thresholds chosen on the validation split.

| Mode | Images | Labels | Result on the test split |
|---|---|---|---|
| **PHAST** | Hubble ACS, F475W + F814W, Andromeda's disk | PHAST DOLPHOT catalogue, ~61 million stars | **98.3% of stars brighter than 22 mag found.** Recall 87.9%, precision 96.5% over all 9.9 million test stars (234 tiles) |
| **Euclid, multi-class** | Euclid Q1, VIS + NISP Y/J/H | Euclid MER + PHZ catalogues | F1: galaxy 0.93, star 0.83, quasar 0.46. 95% of stars and 94% of galaxies found, class aside |
| **Euclid, stars** | Euclid Q1, VIS + NISP Y/J/H | Euclid MER + PHZ catalogues | Precision 0.90, recall 0.76 (validation: 0.90 / 0.83) |
| **Wide-field** (v1) | DSS2 blue / red / near-IR plates, 8–60′ fields | OpenNGC (NGC, IC, addendum) | F1: galaxy 0.83, planetary nebula 0.67, globular cluster 0.51, emission nebula 0.29, open cluster 0.21; the rarer nebula classes are not learned yet |

PHAST recall by magnitude: 20–21 mag 98.6%, 21–22 98.3%, 22–23 96.6%, 23–24 92.6%, 24–25 88.5%, 25–26 84.3%,
26–28 77.4%. Full test and validation summaries, recall-by-magnitude tables and training logs are in
[`results/`](results).

![PHAST test cutout, 10″ × 10″ of Andromeda's disk: left the Hubble image, right Phobetor's detections against the PHAST catalogue (703 stars found, 54 missed, 34 detections not in the catalogue)](docs/phast_ornek.png)
*PHAST, a 200 × 200 pixel (10″ × 10″) cutout from a test strip: green = catalogue star found, yellow = catalogue star
missed, red × = detection with no catalogue entry.*

The wide-field mode is the one with room to grow. A cleaned v2 is planned: merge the nebula classes, take open
clusters from Hunt & Reffert (2023), mask plate defects and handle fields with a missing band.

| | |
|---|---|
| ![Euclid multi-class test image: green circles are stars, orange galaxies, purple quasars, red crosses detections with no catalogue entry](docs/euclid_cok_sinif_test.jpg) | ![LichSpec site: the wide-field mode scanning the DSS2 field around M51 and comparing its detections with the catalogue](docs/arsiv_tarama_M51.jpg) |
| **Euclid, multi-class.** A test cutout: 4 of 5 stars, 171 of 182 galaxies and 2 of 2 quasars found. Green = star, orange = galaxy, purple = quasar, red × = detection not in the catalogue. | **Wide-field on the site.** "Scan its field in the archive image": the browser fetches the DSS2 plates around M51 from IRSA, runs Phobetor and compares what it found with the catalogue. |

![Wide-field training data: DSS2 fields with their OpenNGC labels drawn as ellipses](docs/genis_alan_veri_ornekleri.jpg)
*Wide-field training data: DSS2 fields with the OpenNGC labels drawn at their catalogue size and angle.*

## How it works

- **Input.** Each band is one channel. Pixels are divided by the noise and squeezed with `asinh`, so faint and
  bright sources sit on the same scale and different cameras' units stop mattering. When there is no noise layer,
  the noise is estimated from the image (median absolute deviation).
- **Network.** A small full-resolution U-Net (depth 4). For every pixel and class it outputs the probability that
  an object of that class is centred there, the sub-pixel offset of the centre and the object's properties, read at
  its centre pixel.
- **Loss.** CenterNet focal loss, normalised per class so the rare classes are not drowned out by the common ones;
  Huber loss on properties and soft cross-entropy on vote fractions, each only where the catalogue has a value.
  Ignored sources, pixels without data and pixels flagged as camera defects stay out of the loss, but the network
  still sees them, because real photos have those defects too.
- **Scoring.** Detections are matched to the nearest catalogue object. Per-class precision, recall, F1, the
  confusion table, recall by magnitude and property errors are written for every run.

## Repository layout

```
model/     training, evaluation and prediction (PyTorch); configs/ holds one file per mode
data/      scripts that build the datasets from the archives (Euclid Q1, DSS2 + OpenNGC)
data/phast/  PHAST: cuts tiles from the STScI mosaic with HTTP range requests and attaches the DOLPHOT catalogue
export/    turns a checkpoint into ONNX for the browser, without PyTorch
results/   test and validation summaries and training logs of the trained PHAST and wide-field models
docs/      images used in this README
```

## Quick start

Install PyTorch for your GPU (see [pytorch.org](https://pytorch.org/get-started/locally/)), then:

```
cd model
pip install -r requirements.txt
python prepare.py --config configs/euclid.json --data path/to/euclid_v1 --cache cache/euclid
python train.py --cache cache/euclid --out runs/euclid --steps 20000 --batch 16
python evaluate.py --cache cache/euclid --run runs/euclid
python predict.py --model runs/euclid/en_iyi.pt --out tahminler image.fits
```

[model/README.md](model/README.md) has the commands for every mode (in Turkish), and what each output file holds.

To run a model in the browser:

```
pip install onnx numpy
python export/export_phobetor_onnx.py runs/euclid/en_iyi.pt phobetor_euclid.onnx --check
```

The LichSpec site runs the exported models with onnxruntime-web (WebGPU when available, otherwise WebAssembly).
Nothing is uploaded: the images stay in the visitor's browser.

## Trained models

Each mode has its own release with the PyTorch checkpoint, its config and test results, and the ONNX file the
site uses:

| Mode | Release | Files |
|---|---|---|
| PHAST | [`phast-v2`](https://github.com/ufuksagcan927-star/Phobetor/releases/tag/phast-v2) | `phobetor_phast_v2.pt` (75 MB), `phobetor_phast.onnx` (37 MB) |
| Wide-field | [`genis-v1`](https://github.com/ufuksagcan927-star/Phobetor/releases/tag/genis-v1) | `phobetor_genis_v1.pt` (34 MB), `phobetor_genis.onnx` (17 MB) |
| Euclid, stars | [`euclid-v1`](https://github.com/ufuksagcan927-star/Phobetor/releases/tag/euclid-v1) | `phobetor_euclid.onnx` (9 MB) |

## Data and credits

- **Euclid Q1** (ESA / Euclid Consortium), via IRSA: images and the MER and PHZ catalogues.
- **PHAST**, the Panchromatic Hubble Andromeda Treasury (Dalcanton et al. 2012; Williams et al. 2014), via MAST.
- **DSS2** (the Digitized Sky Survey, STScI; POSS-II and UKST plates), via the IRSA Finder Chart service.
- **OpenNGC** (Mattia Verga), the NGC and IC catalogue with its addendum.

## Licence

Code: MIT. The data and catalogues keep their own terms; see the sources above.
