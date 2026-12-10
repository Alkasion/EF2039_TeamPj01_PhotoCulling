# Face classification (version 3)

This note explains the face-classification module (`photocull/faces/` and
`photocull/models/arcface_backend.py`): what it does, why it was designed this
way, and how to run and test it. For the app as a whole, see `README.md`.

## Goal

Given a folder of photos, the module should put the photos of each person
into their own album. The difficult part is not finding faces but avoiding
mistakes: a photo of one person placed in another person's album is
confusing, and the user may not notice it. Version 3 is therefore designed to
be *conservative*. When it is not sure, it leaves a face in a review album
instead of guessing.

## Why version 3

The earlier backend used MTCNN for detection and InceptionResnetV1 (FaceNet,
trained on VGGFace2) for embeddings. Version 3 changes both the model and the
clustering:

- **Model:** SCRFD + ArcFace from InsightFace (`buffalo_l`). ArcFace is
  trained with an additive angular-margin loss, which explicitly pushes the
  embeddings of different people apart by a fixed angle during training. This
  makes a single distance threshold a more natural way to decide "same
  person or not".
- **Clustering:** complete linkage, which cannot chain faces together the way
  single linkage can (if A looks like B and B looks like C, A and C are still
  kept apart when they are far from each other), followed by extra safety
  checks (described below). The test
  `test_chain_does_not_merge_distant_endpoints` checks exactly this case.

The old FaceNet backend is still in `photocull/models/facenet_backend.py` for
comparison, but it is not used by default.

## How it works

1. **Detect.** SCRFD finds every face in a photo and gives each a box and a
   confidence score. Detection runs at 640 x 640 on the CPU.
2. **Filter.** Faces are ignored if the detection confidence is below 0.65,
   if the face is smaller than 40 pixels on its shorter side, or if the face
   crop is too blurry (Laplacian variance below 25). Such faces give
   unreliable embeddings and are the main source of wrong albums.
3. **Embed.** ArcFace turns each remaining face into a 512-dimensional vector,
   normalised to length 1. Faces of the same person give vectors pointing in
   almost the same direction.
4. **Cluster.** Hierarchical clustering with complete linkage on the cosine
   distance. Two faces can only end up in the same group if *every* pair of
   faces in that group is within a distance of 0.35. A group needs at least
   two faces to become a person.
5. **Same-photo check.** One person cannot appear twice in the same photo, so
   a group that contains two faces from one photo is considered unreliable,
   and its faces go back to the unassigned pool. Mirrors and collages can also
   trigger this, which we accept.
6. **Second pass.** Each unassigned face may join an existing person only if
   (a) it is close to faces from at least two different photos of that person,
   (b) it is closer to that person than to the second-best person by a margin
   of at least 0.08, and (c) that person's album has no other face from the
   same photo. The existing groups are frozen during this step, so one
   uncertain face cannot pull others along with it.
7. **Albums.** Each person becomes an album. Faces that still match no one
   are placed in **Needs review**, and photos with no usable face (or that
   could not be read) are placed in **No usable face**.

## Running it

The face packages are part of `requirements.txt`, so the normal installation
in `README.md` is enough. For an environment that already has everything
else, only the face packages can be added with:

```bash
python -m pip install -r requirements-arcface.txt
```

Then:

```bash
python app.py                                   # web UI, "People" tab
python -m photocull faces /path/to/photos       # command line, JSON report
```

The `buffalo_l` weights (about 280 MB) are downloaded to
`~/.insightface/models` on the first run. Their licence allows
non-commercial research use only.

All photo formats supported by the shared loader in `photocull/io_utils.py`
work here too, including HEIC and camera RAW.

## Exporting albums

**Copy all albums to folders** in the web UI copies the photos into a new
folder named `PhotoCull_<date>_...` inside the chosen output folder, with one
subfolder per person (`person_01`, `person_02`, ...) plus `needs_review` and
`no_usable_face`. The originals are only copied: they are never moved,
changed or deleted. A photo with two people is copied into both albums. The
output folder must be outside the scanned folder, so that the copies are not
picked up by the next scan.

## Privacy

Face embeddings are biometric data. They exist only in memory while the
program runs; they are never written to disk, printed, or stored in the web
UI's state. Everything runs on the local computer.

## Tests

```bash
python -m pytest tests/test_faces*.py -q
```

The tests use a fake face backend with hand-made embeddings, so they run in a
few seconds without the real model. They check the rules described above, for
example:

- a chain of similar faces does not merge its two distant ends,
- two faces from the same photo are never placed in one person's album,
- an ambiguous face (close to two people) stays in the review album,
- low-confidence detections are dropped,
- the result does not depend on the order in which photos are given,
- export copies photos and leaves the originals untouched.

They do not measure the accuracy of ArcFace itself; that can only be judged
on real photos.
