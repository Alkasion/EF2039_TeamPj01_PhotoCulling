"""File-system helpers shared by every module: scanning, loading, previews, safe moving.

Supported formats
-----------------
* Common formats (JPEG, PNG, ...) are opened with Pillow.
* iPhone HEIC/HEIF photos are opened through the ``pillow-heif`` plug-in.
* Camera RAW files (Panasonic .RW2, Canon .CR2/.CR3, Nikon .NEF, Sony .ARW,
  .DNG, ...) are decoded with ``rawpy`` (a LibRaw wrapper). For speed the
  JPEG preview that the camera embeds inside the RAW file is used; the full
  RAW development is only a fallback when no embedded preview exists.

Browsers cannot display HEIC or RAW files, so ``preview_path`` converts them
to a small JPEG copy for the web UI. The original file is never modified.
"""

import hashlib
import io
import shutil
from pathlib import Path

from PIL import Image, ImageOps

# Formats Pillow opens without any plug-in.
STANDARD_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Apple HEIC / HEIF photos (need the pillow-heif package).
HEIF_EXTENSIONS = {".heic", ".heif"}

# Camera RAW formats decoded by rawpy / LibRaw.
RAW_EXTENSIONS = {
    ".rw2",  # Panasonic / Leica
    ".cr2", ".cr3",  # Canon
    ".nef", ".nrw",  # Nikon
    ".arw", ".srf", ".sr2",  # Sony
    ".orf",  # Olympus / OM System
    ".raf",  # Fujifilm
    ".pef",  # Pentax
    ".dng",  # Adobe DNG (also many phones)
}

# Every extension that is treated as a photo when scanning a folder.
IMAGE_EXTENSIONS = STANDARD_EXTENSIONS | HEIF_EXTENSIONS | RAW_EXTENSIONS

# Formats a web browser can show directly in the UI gallery.
BROWSER_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def scan_images(folder: str | Path, recursive: bool = True) -> list[Path]:
    """Return every image file under ``folder`` in a stable, sorted order."""
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(f"Not a folder: {root}")

    candidates = root.rglob("*") if recursive else root.glob("*")
    return sorted(
        path
        for path in candidates
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTENSIONS  # .RW2 and .rw2 both match
        and not path.name.startswith(".")  # skip hidden files such as macOS "._x.jpg"
    )


def _register_heif_support() -> None:
    """Teach Pillow to open HEIC/HEIF files (needs the pillow-heif package)."""
    try:
        from pillow_heif import register_heif_opener
    except ImportError as error:
        raise ImportError(
            "Opening HEIC/HEIF photos needs the 'pillow-heif' package: pip install pillow-heif"
        ) from error
    register_heif_opener()  # safe to call more than once


# LibRaw stores the camera orientation as a "flip" code; map it to a Pillow rotation.
RAW_FLIP_TO_TRANSPOSE = {
    3: Image.Transpose.ROTATE_180,
    5: Image.Transpose.ROTATE_90,  # rotate 90 degrees counter-clockwise
    6: Image.Transpose.ROTATE_270,  # rotate 90 degrees clockwise
}


def _load_raw(path: Path, max_size: int | None = None) -> Image.Image:
    """Decode a camera RAW file into an upright RGB image."""
    try:
        import rawpy
    except ImportError as error:
        raise ImportError(
            "Opening camera RAW files (.RW2, .CR2, .NEF, ...) needs the 'rawpy' package: "
            "pip install rawpy"
        ) from error

    with rawpy.imread(str(path)) as raw_file:
        # Fast path: use the full-size JPEG preview embedded by the camera.
        try:
            thumbnail = raw_file.extract_thumb()
        except (rawpy.LibRawNoThumbnailError, rawpy.LibRawUnsupportedThumbnailError):
            thumbnail = None

        if thumbnail is not None and thumbnail.format == rawpy.ThumbFormat.JPEG:
            preview_image = Image.open(io.BytesIO(thumbnail.data))
            full_size = preview_image.size  # size before any reduced decoding
            if max_size is not None:
                preview_image.draft("RGB", (max_size, max_size))  # fast reduced decode
            preview_image = ImageOps.exif_transpose(preview_image).convert("RGB")
            # The embedded preview may lack orientation data; use LibRaw's flip code.
            if "exif" not in preview_image.info:
                rotation = RAW_FLIP_TO_TRANSPOSE.get(raw_file.sizes.flip)
                if rotation is not None:
                    preview_image = preview_image.transpose(rotation)
            # Keep the full preview size, swapped if the photo was turned by 90 degrees.
            if (preview_image.width < preview_image.height) != (full_size[0] < full_size[1]):
                full_size = (full_size[1], full_size[0])
            preview_image.info["original_size"] = full_size
            return preview_image

        if thumbnail is not None and thumbnail.format == rawpy.ThumbFormat.BITMAP:
            return Image.fromarray(thumbnail.data).convert("RGB")

        # Slow path: develop the RAW data itself (half size is plenty for culling).
        rgb_array = raw_file.postprocess(use_camera_wb=True, half_size=True)
        return Image.fromarray(rgb_array).convert("RGB")


def original_size(image: Image.Image) -> tuple[int, int]:
    """Return the (width, height) of the photo file, even for a downscaled image.

    ``load_image`` stores the full size in ``image.info`` before shrinking, so
    boxes found on a small copy can be scaled back to the original photo.
    """
    return image.info.get("original_size", image.size)


def scale_box_to_original(box: tuple[int, int, int, int], image: Image.Image) -> tuple[int, int, int, int]:
    """Map a box found on a downscaled image back to full-photo pixel coordinates."""
    full_width, full_height = original_size(image)
    scale_x = full_width / image.width
    scale_y = full_height / image.height
    left, top, right, bottom = box
    return (
        round(left * scale_x),
        round(top * scale_y),
        min(full_width, round(right * scale_x)),
        min(full_height, round(bottom * scale_y)),
    )


def _shrink(image: Image.Image, max_size: int | None) -> Image.Image:
    """Downscale so the long side is at most ``max_size``; keep the original size."""
    full_size = original_size(image)
    if max_size is not None and max(image.size) > max_size:
        image.thumbnail((max_size, max_size), Image.Resampling.BILINEAR)
    image.info["original_size"] = full_size
    return image


def load_image(path: str | Path, max_size: int | None = None) -> Image.Image:
    """Open any supported photo as upright RGB.

    ``max_size`` limits the long side of the returned image. The AI models in
    this app work on small inputs (CLIP 224 px, pHash 32 px), so decoding a
    20-megapixel photo at full size wastes most of the time. For JPEG files
    Pillow's "draft" mode decodes directly at 1/2, 1/4 or 1/8 scale, which is
    several times faster than decoding everything and shrinking afterwards.
    """
    photo_path = Path(path)
    extension = photo_path.suffix.lower()

    # Camera RAW files need LibRaw instead of Pillow.
    if extension in RAW_EXTENSIONS:
        return _shrink(_load_raw(photo_path, max_size), max_size)

    # HEIC/HEIF files need the plug-in registered before Pillow can open them.
    if extension in HEIF_EXTENSIONS:
        _register_heif_support()

    with Image.open(photo_path) as raw_image:
        full_size = raw_image.size
        # Fast JPEG decoding at reduced scale (does nothing for other formats).
        if max_size is not None:
            raw_image.draft("RGB", (max_size, max_size))
        upright_image = ImageOps.exif_transpose(raw_image).convert("RGB")

    # A 90-degree EXIF rotation swaps width and height of the original too.
    if (upright_image.width < upright_image.height) != (full_size[0] < full_size[1]):
        full_size = (full_size[1], full_size[0])
    upright_image.info["original_size"] = full_size
    return _shrink(upright_image, max_size)


def preview_path(path: str | Path, cache_dir: str | Path, max_size: int = 1280) -> Path:
    """Return a path the web browser can display for ``path``.

    Browser-friendly files are returned unchanged. HEIC and RAW files are
    converted once into a JPEG preview inside ``cache_dir`` (outside the photo
    folder); later calls reuse that preview.
    """
    photo_path = Path(path)
    if photo_path.suffix.lower() in BROWSER_EXTENSIONS:
        return photo_path

    # Name the preview after the full source path so two "IMG_0001.RW2" files
    # in different folders never share a preview.
    cache_folder = Path(cache_dir)
    cache_folder.mkdir(parents=True, exist_ok=True)
    path_digest = hashlib.sha1(str(photo_path.resolve()).encode("utf-8")).hexdigest()[:12]
    preview_file = cache_folder / f"{photo_path.stem}_{path_digest}.jpg"

    # Rebuild the preview only when it is missing or older than the photo.
    if not preview_file.exists() or preview_file.stat().st_mtime < photo_path.stat().st_mtime:
        preview_image = load_image(photo_path, max_size=max_size)
        preview_image.save(preview_file, format="JPEG", quality=85)
    return preview_file


def move_to_review(path: str | Path, review_dir: str | Path) -> Path:
    """Move a photo into the review folder instead of deleting it.

    PhotoCull never deletes a file. Cleanup candidates are moved here so the
    user can inspect them and decide. Returns the new location.
    """
    source = Path(path)
    target_dir = Path(review_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # Avoid overwriting an existing file with the same name: add _1, _2, ...
    target = target_dir / source.name
    suffix_index = 1
    while target.exists():
        target = target_dir / f"{source.stem}_{suffix_index}{source.suffix}"
        suffix_index += 1

    shutil.move(str(source), str(target))
    return target
