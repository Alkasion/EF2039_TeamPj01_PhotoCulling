"""Write the face-clustering result to folders the user can browse.

What it does
------------
* ``export_person_albums``  copies each person's photos into ``person_00/``,
  ``person_01/``, ... and the unclustered ones into ``unclustered/``.
* ``save_face_thumbnails``  crops every detected face and saves it as a small
  square image, so the UI can show who "person 0" actually is.

Why it only copies
------------------
PhotoCull never deletes or moves an original in this step. A photo with two
people belongs in two albums, so copying is the only safe choice, and an
existing file in the output folder is never overwritten by a different photo.

Privacy rule: face embeddings are biometric data and are never written to
disk. This module writes only photo copies and cropped thumbnails, on the
local machine.
"""

import filecmp
import shutil
from pathlib import Path

from PIL import ImageOps

from photocull.io_utils import load_image
from photocull.types import PersonCluster

# Extra border around a face box, as a fraction of the box width / height.
THUMBNAIL_MARGIN = 0.2


def person_folder_name(person_id: int) -> str:
    """Return the folder name of a person: ``person_00`` ... or ``unclustered``."""
    return "unclustered" if person_id < 0 else f"person_{person_id:02d}"


def copy_without_overwriting(source: Path, target_dir: Path) -> Path:
    """Copy ``source`` into ``target_dir`` and return the path of the copy.

    If the name is taken by a different file, ``_1``, ``_2``, ... is added to
    the name. If the very same photo is already there (for example the export
    was run twice), that existing copy is reused instead of duplicated.
    """
    target = target_dir / source.name
    suffix_index = 1
    while target.exists():
        if filecmp.cmp(source, target, shallow=False):
            return target
        target = target_dir / f"{source.stem}_{suffix_index}{source.suffix}"
        suffix_index += 1

    shutil.copy2(source, target)
    return target


def export_person_albums(
    clusters: list[PersonCluster], output_dir: str | Path
) -> dict[int, Path]:
    """Copy each person's photos into their own folder under ``output_dir``.

    Returns ``{person_id: album folder}``. Originals are only read, never moved
    or deleted. A photo showing several people is copied into each album.
    """
    album_dirs: dict[int, Path] = {}
    for cluster in clusters:
        # One folder per person.
        album_dir = Path(output_dir) / person_folder_name(cluster.person_id)
        album_dir.mkdir(parents=True, exist_ok=True)
        album_dirs[cluster.person_id] = album_dir

        # Copy every photo of this person; skip one that has disappeared since
        # the clustering ran (for example it was moved to the review folder).
        for photo_path in cluster.photos:
            if photo_path.is_file():
                copy_without_overwriting(photo_path, album_dir)
    return album_dirs


def save_face_thumbnails(
    clusters: list[PersonCluster], output_dir: str | Path, size: int = 160
) -> dict[int, list[Path]]:
    """Save a ``size`` x ``size`` PNG crop of every face, grouped by person.

    Returns ``{person_id: [thumbnail paths]}`` in the same order as
    ``cluster.faces``. Thumbnails are named ``face_000.png``, ``face_001.png``,
    ... and replace older thumbnails from a previous run.
    """
    thumbnail_paths: dict[int, list[Path]] = {}
    for cluster in clusters:
        # One thumbnail folder per person.
        person_dir = Path(output_dir) / person_folder_name(cluster.person_id)
        person_dir.mkdir(parents=True, exist_ok=True)
        thumbnail_paths[cluster.person_id] = []

        for face_index, face in enumerate(cluster.faces):
            # A photo that can no longer be opened simply gets no thumbnail.
            try:
                image = load_image(face.path)
            except (OSError, ValueError):
                continue

            # Grow the face box by a margin, but stay inside the image.
            left, top, right, bottom = face.box
            margin_x = int((right - left) * THUMBNAIL_MARGIN)
            margin_y = int((bottom - top) * THUMBNAIL_MARGIN)
            crop_box = (
                max(0, left - margin_x),
                max(0, top - margin_y),
                min(image.width, right + margin_x),
                min(image.height, bottom + margin_y),
            )

            # A box that lies outside the image leaves nothing to crop.
            if crop_box[2] <= crop_box[0] or crop_box[3] <= crop_box[1]:
                continue

            # Crop the face and scale it to a square without distorting it.
            thumbnail = ImageOps.fit(image.crop(crop_box), (size, size))

            thumbnail_path = person_dir / f"face_{face_index:03d}.png"
            thumbnail.save(thumbnail_path)
            thumbnail_paths[cluster.person_id].append(thumbnail_path)
    return thumbnail_paths
