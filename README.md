# PhotoCull

PhotoCull is a local, privacy-first photo-culling app. "Culling" means going
through a large set of photos and deciding which ones to keep. After a trip or
an event, a phone or camera often holds hundreds of photos, many of which are
burst shots, resized copies, or blurry versions of the same scene. Sorting them
by hand is slow and tiring.

PhotoCull looks through a folder of photos and helps with two tasks:

1. **Finding duplicates.** It groups photos that show the same shot and
   recommends the best one in each group.
2. **Sorting by person.** It recognises the faces in the photos and builds one
   album per person.

The work is done by three pretrained AI models that run on your own computer.
No photo is uploaded anywhere, and no file is ever deleted: PhotoCull only
makes suggestions, and it changes files only when you explicitly ask.

This is the term project for EF2039 (AI Programming), whose theme is "from an
AI model to a user application". Our goal was not to train a new model, but to
take existing pretrained models and turn them into a tool that a person
without any machine-learning background can actually use.

## What the app does

| Feature | What you get | How it works |
| --- | --- | --- |
| Duplicates and best shot | Groups of identical or nearly identical photos (burst shots, resized copies), with one recommended photo to keep per group | Perceptual hash (no AI) for exact copies, plus CLIP image embeddings for near duplicates, plus a quality score to pick the best shot |
| People | Photos grouped by the person who appears in them | SCRFD finds the faces, ArcFace turns each face into a vector, and the vectors are clustered so that each cluster is one person |

PhotoCull only *suggests*. On request it moves the redundant duplicates into a
separate review folder, or copies photos into person albums. In both cases the
original photos are never deleted.

## How it works

The diagram below shows the whole pipeline. Both features start from the same
list of photo files, and their results end up in the same JSON report and web
UI.

```mermaid
flowchart TD
    A[Photo folder] --> B[scan_images: list photo files]

    B --> D1[Perceptual hash]
    B --> D2[CLIP image embedding]
    D1 --> D3[Group exact and near duplicates]
    D2 --> D3
    D3 --> D4[Quality score: pick the best shot]

    B --> F1[SCRFD: detect faces]
    F1 --> F2[ArcFace: face embedding]
    F2 --> F3[Complete linkage + second-pass assignment]

    D4 --> R[JSON report / web UI]
    F3 --> R
    R -->|only on request| M[Move redundant photos to the review folder - never delete]
```

### Step 0: Reading the photos

`scan_images` walks through the chosen folder (including its subfolders) and
collects every file with a supported image extension. Hidden files such as the
`._photo.jpg` files that macOS creates on external drives are skipped. The list
is sorted, so the same folder always gives the same order and therefore the
same result.

Each photo is then opened as an upright RGB image. "Upright" matters because
phones usually store a photo in the sensor's orientation and only record the
rotation in the EXIF metadata. If the rotation were ignored, the same photo
could look different to the models depending on how the phone was held.

For speed, the duplicate search does not analyse photos at full size. A
modern phone photo has 12 to 50 megapixels, but CLIP only looks at a 224 x 224
input and the perceptual hash only at 32 x 32. PhotoCull therefore decodes
each photo at a reduced size (long side at most 1024 pixels). For JPEG files,
Pillow can decode directly at 1/2, 1/4 or 1/8 scale, which is several times
faster than decoding the full image and shrinking it afterwards. The original
size is still remembered, so the resolution part of the quality score is
computed on the real photo size.

### Step 1: Finding duplicates

Duplicate detection has two stages, because "the same photo" can mean two
different things.

**Stage 1: exact duplicates with a perceptual hash.** A normal file checksum
(such as MD5) changes completely if a single byte of the file changes, so it
cannot recognise a photo that was resized or re-saved. A *perceptual hash*
(pHash) instead summarises what the image *looks like* in 64 bits. It
shrinks the image to 32 x 32 grayscale, applies a discrete cosine transform
(the same transform JPEG uses), and keeps only the low-frequency part, which
describes the rough structure of the picture. Two copies of the same photo
therefore get almost the same 64 bits even after resizing or recompression.

The difference between two hashes is measured with the *Hamming distance*,
which is the number of bits that differ. By default two photos count as exact
duplicates when at most 4 of the 64 bits differ. This stage needs no AI model,
so it is fast and always available.

**Stage 2: near duplicates with CLIP.** Burst shots taken half a second apart
are not copies: the person may have blinked or the camera may have moved a
little, so their hashes can differ a lot. To catch these, PhotoCull uses
CLIP, a neural network trained by OpenAI on hundreds of millions of image and
text pairs. CLIP turns an image into a 512-dimensional vector called an
*embedding*. Images with similar content get vectors that point in similar
directions.

The similarity of two embeddings is measured with the *cosine similarity*,
the cosine of the angle between the two vectors. It is 1 when the vectors
point in exactly the same direction and smaller when they differ. Two photos
count as near duplicates when their cosine similarity is at least 0.93. This
value is deliberately strict, so that two different photos of the same place
are not merged by mistake.

Loading CLIP takes several seconds, so the app loads it once and reuses it for
every later scan. In a small test with 8 sample photos, the first scan took
2.9 seconds (mostly loading the model) and the second scan 0.1 seconds. If CLIP cannot be loaded (for example because
there is no internet connection on the very first run), the pipeline prints a
warning and continues with stage 1 only.

**Building groups with union-find.** Both stages produce *pairs* of matching
photos ("photo 2 looks like photo 5"), but the user wants *groups*. If A
matches B and B matches C, all three belong together even if A and C were
never matched directly. This is exactly the problem that the *union-find*
(disjoint-set) data structure solves: every photo starts in its own set, and
every match merges two sets. A group is labelled `exact` if the hash matches
alone connect all of its members, and `near` if at least one CLIP match was
needed.

**Choosing the best shot.** Within each group, PhotoCull recommends the photo
with the highest quality score. The score is a number between 0 and 1 made
from three simple measures:

| Measure | Weight | Idea |
| --- | --- | --- |
| Sharpness | 0.60 | The variance of the Laplacian, an edge filter. A sharp photo has strong edges and a high variance; a blurry photo has weak edges and a low variance. It is measured on a copy resized to 512 pixels, so a small copy does not look sharper than its original. |
| Exposure | 0.25 | Photos that are very dark or very bright lose points, and so do photos where many pixels are pure black or pure white (detail lost by clipping). |
| Resolution | 0.15 | More pixels is better, up to 12 megapixels, a typical phone-camera size. |

Sharpness has the largest weight because a blurry shot is the most common
reason to throw a photo away. These weights are reasonable defaults chosen by
us, not values tuned on a labelled dataset. If two photos get the same score,
the larger one wins, and then the file name decides, so the answer is always
the same for the same input.

### Step 2: Sorting photos by person

Grouping by person also takes several steps, because a photo can contain
several faces, and a face can be small, blurry or turned away.

**Face detection with SCRFD.** SCRFD is a face detector from the InsightFace
project. For each photo it returns a box around every face and a confidence
score. PhotoCull then drops faces that are unlikely to be recognised
correctly:

- faces whose detection confidence is below 0.65,
- faces smaller than 40 pixels on their shorter side,
- faces that are too blurry (Laplacian variance of the face crop below 25).

Dropping these faces is a deliberate choice. A wrong album is worse for the
user than a photo left in the review album, so the pipeline prefers to say
"not sure" rather than guess.

**Face embeddings with ArcFace.** Each remaining face is turned into a
512-dimensional embedding by ArcFace. ArcFace was trained so that two photos
of the *same* person give vectors pointing in almost the same direction, while
different people give vectors far apart. This lets us compare faces using the
cosine distance (1 minus the cosine similarity).

**Clustering with complete linkage.** We do not know in advance how many
people appear in the photos, so a method like k-means, which needs the number
of clusters, does not fit. Instead PhotoCull uses *hierarchical clustering*
with *complete linkage*. It starts with every face in its own cluster and
repeatedly merges the two closest clusters. With complete linkage, the
distance between two clusters is the distance between their two *farthest*
faces, so the merging stops before any two faces in one cluster are more than
0.35 apart. This is stricter than single linkage, which can chain together two
different people through a series of similar-looking faces. A cluster needs
at least two faces to count as a person.

**Safety checks after clustering.**

1. *Same-photo check.* One person cannot appear twice in the same photo. If a
   cluster contains two different faces from one photo, the cluster is
   unreliable, and its faces are sent to the review album. (Mirrors and
   collages can trigger this check too, which is an acceptable price.)
2. *Second pass.* Faces that were left out are given a second chance. A face
   joins an existing person only when the evidence is strong: it must be
   close to faces from at least two different photos of that person, it must
   be clearly closer to that person than to the runner-up, and the target
   album must not already contain another face from the same photo.

Faces that still match nobody go to the **Needs review** album, and photos in
which no usable face was found are listed as **No usable face**.

## AI models

All models are used as published: we use their pretrained weights and do no
fine-tuning.

| Model | Source | Used for | Licence |
| --- | --- | --- | --- |
| OpenCLIP ViT-B/32, `openai` weights | [mlfoundations/open_clip](https://github.com/mlfoundations/open_clip), weights from [openai/CLIP](https://github.com/openai/CLIP) | Image embeddings for near-duplicate grouping | MIT (code and weights) |
| SCRFD + ArcFace (`buffalo_l`) | [InsightFace](https://github.com/deepinsight/insightface) | Face detection and 512-dimensional identity embeddings | MIT code; the pretrained weights are for non-commercial research only |
| MTCNN + InceptionResnetV1 (VGGFace2), legacy | [timesler/facenet-pytorch](https://github.com/timesler/facenet-pytorch) | An earlier face backend, kept in `facenet_backend.py` for comparison; not used by default | MIT (code). The weights were trained on VGGFace2, which was released for non-commercial research |

Because the face-model weights are licensed for non-commercial research only,
PhotoCull must not be used commercially as it is.

## Requirements

- **Python 3.12 exactly.** The code uses Python 3.12 features (the `type`
  statement and `itertools.batched`). Python 3.13 or newer is not supported,
  because facenet-pytorch 2.6.0 requires torch 2.2, which has no builds for
  3.13. `pyproject.toml` declares `requires-python = ">=3.12,<3.13"`, and the
  package stops with a clear error message on any other version.
- **A normal laptop is enough.** Everything runs on the CPU. CLIP uses an
  NVIDIA GPU or an Apple-silicon GPU automatically when PyTorch can see one,
  which makes it faster; the face models always run on the CPU.
- **Disk space** for PyTorch and for the model weights (about 0.6 GB to
  download once and about 1 GB on disk; see below).
- **Internet access** for the installation and for the first run only.

## Installation

With conda (recommended):

```bash
# 1. Get the code
git clone https://github.com/Alkasion/TeamProject01_PhotoCulling.git
cd TeamProject01_PhotoCulling

# 2. Create the conda environment "photocull" (Python 3.12 + requirements.txt)
conda env create -f environment.yml

# 3. Activate it
conda activate photocull
```

Without conda, any Python 3.12 virtual environment works:

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` already includes the face-model packages (`insightface`,
`onnxruntime`). On macOS, `insightface` is compiled from source during the
installation, which can take a few minutes.

The versions in `requirements.txt` are pinned together on purpose
(`torch==2.2.2`, `torchvision==0.17.2`, `numpy<2`, `pillow==10.2.0`,
`open_clip_torch==2.24.0`, `insightface==0.7.3`, `onnxruntime==1.20.1`,
`gradio==4.44.1`, and others). Many of these libraries depend on each other.
For example, `opencv-python-headless` 4.12 and newer require numpy 2, while
torch 2.2 requires numpy 1. Upgrading one package alone can therefore break
the others, so please change them together and run the tests afterwards.

### Model weights

The weights are **not** stored in this repository because they are large.
Each library downloads its own weights automatically the first time the model
is used and keeps them in a local cache, so later runs work offline:

| Model | Downloaded from | Default cache folder |
| --- | --- | --- |
| OpenCLIP ViT-B/32 (`openai`) | OpenAI's public model storage, via `open_clip` | `~/.cache/clip` |
| InsightFace `buffalo_l` (about 280 MB download) | InsightFace model releases on GitHub | `~/.insightface/models` |
| InceptionResnetV1 (VGGFace2), legacy | GitHub releases of `timesler/facenet-pytorch` | the PyTorch cache, `~/.cache/torch/checkpoints` |
| MTCNN, legacy | already included in the `facenet-pytorch` package | - |

Only the weights travel over the network. No photo is ever sent anywhere.

## Supported photo formats

| Format | Extensions | Read with |
| --- | --- | --- |
| Common images | .jpg .jpeg .png .bmp .webp .tif .tiff | Pillow |
| Apple HEIC/HEIF | .heic .heif | `pillow-heif` |
| Camera RAW | .rw2 (Panasonic) .cr2 .cr3 (Canon) .nef .nrw (Nikon) .arw .srf .sr2 (Sony) .orf (Olympus) .raf (Fujifilm) .pef (Pentax) .dng | `rawpy` (LibRaw) |

Extensions are matched case-insensitively, so `.RW2` works as well as `.rw2`.

A RAW file holds the raw sensor data, which has to be "developed" into a
normal image first. This is slow, so for RAW files PhotoCull analyses the JPEG
preview that the camera embeds inside the file. That preview is large enough
for culling and is read in a fraction of the time. Full RAW development is
used only when a file has no embedded preview.

Web browsers cannot display HEIC or RAW files. The web UI therefore shows
these photos through temporary JPEG previews saved in the system's temporary
folder (`photocull_previews`). The original files are never changed.

## Usage

### Command line

```bash
python -m photocull dedup   <folder>   # duplicate groups and the best shot of each
python -m photocull faces   <folder>   # person clusters
python -m photocull all     <folder>   # all of the above
```

The command prints a short summary and writes the full result to a JSON
report. Without `--apply`, the command line only reads photos and changes
nothing.

Options:

| Option | Meaning |
| --- | --- |
| `--hash-only` | Duplicates: use perceptual hashes only (fast, no AI model needed) |
| `--apply` | Duplicates: move the redundant photos into `<review-dir>/duplicates`. Files are moved, never deleted. Without this flag nothing is changed. |
| `--report PATH` | Where to write the JSON report (default `photocull_report.json`) |
| `--review-dir PATH` | Folder that receives the moved photos (default `_review`) |
| `--hash-threshold N` | Maximum Hamming distance for an exact duplicate (default 4). A larger value finds more duplicates but also more false matches. |
| `--similarity-threshold X` | Minimum CLIP cosine similarity for a near duplicate (default 0.93). A smaller value groups more loosely related photos. |

Examples:

```bash
python -m photocull dedup ~/Pictures/trip --hash-only
python -m photocull all ~/Pictures/trip --report trip_report.json
python -m photocull dedup ~/Pictures/trip --apply --review-dir ~/Pictures/trip_review
```

If a moved file has the same name as a file already in the review folder, it
gets a suffix such as `_1`, so nothing is overwritten.

### Web UI

```bash
python app.py
```

Then open the local address printed in the terminal (by default
<http://127.0.0.1:7860>). The app is served from your own computer only; no
public share link is created.

1. Type the photo folder path and press **Scan**. The tabs are filled one
   after another, so you can look at the duplicates while the faces are still
   being processed.
2. **Duplicates** tab: every group is shown with its best shot labelled
   "BEST, keep". Tick *hash only (fast, no AI model)* before scanning to skip
   CLIP. *Move redundant photos to review folder* moves (does not delete) the
   other photos of each group into `<review folder>/duplicates`.
3. **People** tab: each person is shown as an album cover; click it to see
   that person's photos. Use **Scan people only** to skip the duplicate
   search, or **Copy all albums to folders** to export copies. The export goes
   into a new folder named `PhotoCull_<date>_...`, with one subfolder per
   person plus `needs_review` and `no_usable_face`. The output folder must be
   outside the scanned folder, so that a later scan does not pick up the
   copies.

Each tab works on its own: if the library for one model is not installed,
that tab shows a message and the other tabs keep working.

## Running the tests

```bash
python -m pytest -q
```

The tests use small synthetic images and fake face backends, so they need
neither PyTorch nor any downloaded weights, and they finish in a few seconds.
They check the logic around the models (grouping, scoring, clustering, file
handling); they do not measure how accurate the real models are.

## Project structure

```
TeamProject01_PhotoCulling/
├── app.py                      Gradio web UI (formatting, handlers, layout)
├── requirements.txt            pinned dependencies (Python 3.12)
├── requirements-arcface.txt    face-model packages only, for an existing environment
├── environment.yml             conda environment "photocull"
├── FACE_V3.md                  notes on the face-classification module
├── photocull/
│   ├── __main__.py             enables "python -m photocull"
│   ├── cli.py                  command-line interface
│   ├── types.py                result dataclasses shared by all modules
│   ├── io_utils.py             scan a folder, load an image, move to review
│   ├── report.py               JSON report
│   ├── models/
│   │   ├── base.py             model interfaces (embedder, face backend)
│   │   ├── clip_embedder.py    OpenCLIP wrapper
│   │   ├── arcface_backend.py  SCRFD + ArcFace wrapper (default face backend)
│   │   └── facenet_backend.py  MTCNN + InceptionResnetV1 wrapper (legacy)
│   ├── duplicates/             hashing, grouping, quality score, pipeline
│   └── faces/                  clustering, export, pipeline
└── tests/                      unit tests (fake models, synthetic images)
```

Every pipeline depends on the small interfaces in `photocull/models/base.py`
instead of on a concrete model. For example, the face pipeline only needs
"something that detects faces and returns embeddings". This has two benefits.
First, the tests can pass in a tiny fake model, so they run without the real
weights. Second, a model can be replaced without touching the pipeline; this
is how we switched from the FaceNet backend to ArcFace. The heavy libraries
(torch, open_clip, insightface) are also imported only when a model is
actually created, so each team member could develop and test their module
independently.

## Privacy principles

Photos are personal data, and faces are biometric data, so we followed four
rules throughout the project:

1. **Everything is local.** All models run on your computer.
2. **Nothing is uploaded.** The only network traffic is the one-time download
   of model weights. The web UI listens on `127.0.0.1` only and creates no
   public share link.
3. **Nothing is deleted.** Cleanup candidates are moved to a review folder,
   and only when you ask (`--apply` or the button in the UI). Album export
   only copies.
4. **Face embeddings are never saved.** They are biometric data, so they
   exist only in memory while the program runs. They are never written to a
   file, printed, logged or included in the report.

One thing to know: to display a photo, Gradio keeps a temporary preview copy
in the system's temporary folder on your own computer (for example
`/tmp/gradio`). You can delete that folder after closing the app.

## Known limitations

- If a camera saves RAW+JPEG pairs, the RAW and its JPEG are grouped as
  duplicates of each other. Check such groups before moving files.
- CLIP compares overall content, so a mirrored copy of a photo is grouped as
  a near duplicate of the original.
- Every photo hash is compared with every other one, so the time for stage 1
  grows with the square of the number of photos. This is fine for a few
  thousand photos but would need an index for very large libraries.
- The quality-score weights and the clustering thresholds were chosen by hand
  as reasonable defaults; they were not tuned on a labelled dataset.
- Faces that are very small, blurry or seen from the side are often left in
  the review album instead of being assigned to a person.

## Roadmap

- **v0.1** - duplicate grouping and best-shot recommendation
- **v0.2** - face detection and per-person clustering
- **v0.3** - web UI

## Team and roles

| Member | Role |
| --- | --- |
| Euihyeon Hwang | Duplicate grouping, best shot, CLIP embedder, integration |
| Seokjin Yang | Face detection and clustering |
| Geumhyeong Lee | UI, documentation |
