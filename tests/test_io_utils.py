"""Tests for photocull.io_utils: format detection, RAW/HEIC loading, previews."""

import io
import subprocess
import sys
import types
from pathlib import Path

import pytest
from PIL import Image

from photocull import io_utils


def test_scan_finds_raw_and_heic_case_insensitively(tmp_path: Path):
    # Extensions in upper and lower case, plus files that must be ignored.
    for name in ["P1000123.RW2", "IMG_0001.HEIC", "a.jpg", "b.dng", "notes.txt", "._P1000123.RW2"]:
        (tmp_path / name).write_bytes(b"x")
    found = [path.name for path in io_utils.scan_images(tmp_path)]
    assert found == ["IMG_0001.HEIC", "P1000123.RW2", "a.jpg", "b.dng"]


def make_fake_rawpy(thumbnail_image: Image.Image | None, flip: int = 0, developed=None):
    """Build a stand-in for the rawpy module that returns the given preview."""
    fake = types.ModuleType("rawpy")

    class LibRawNoThumbnailError(Exception):
        pass

    class LibRawUnsupportedThumbnailError(Exception):
        pass

    class ThumbFormat:
        JPEG = "jpeg"
        BITMAP = "bitmap"

    class FakeRaw:
        sizes = types.SimpleNamespace(flip=flip)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_thumb(self):
            if thumbnail_image is None:
                raise LibRawNoThumbnailError()
            buffer = io.BytesIO()
            thumbnail_image.save(buffer, format="JPEG")
            return types.SimpleNamespace(format=ThumbFormat.JPEG, data=buffer.getvalue())

        def postprocess(self, **kwargs):
            return developed

    fake.LibRawNoThumbnailError = LibRawNoThumbnailError
    fake.LibRawUnsupportedThumbnailError = LibRawUnsupportedThumbnailError
    fake.ThumbFormat = ThumbFormat
    fake.imread = lambda path: FakeRaw()
    return fake


def test_raw_uses_embedded_preview_and_applies_flip(tmp_path, monkeypatch):
    # A landscape preview with camera flip 6 (rotated 90 degrees clockwise) becomes portrait.
    monkeypatch.setitem(sys.modules, "rawpy", make_fake_rawpy(Image.new("RGB", (60, 40), "red"), flip=6))
    raw_path = tmp_path / "P1000123.RW2"
    raw_path.write_bytes(b"fake raw")
    image = io_utils.load_image(raw_path)
    assert image.mode == "RGB" and image.size == (40, 60)


def test_raw_without_preview_is_developed(tmp_path, monkeypatch):
    import numpy as np

    developed = np.full((30, 50, 3), 200, dtype=np.uint8)
    monkeypatch.setitem(sys.modules, "rawpy", make_fake_rawpy(None, developed=developed))
    raw_path = tmp_path / "x.nef"
    raw_path.write_bytes(b"fake raw")
    assert io_utils.load_image(raw_path).size == (50, 30)


def test_missing_rawpy_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "rawpy", None)  # makes "import rawpy" fail
    raw_path = tmp_path / "x.rw2"
    raw_path.write_bytes(b"fake raw")
    with pytest.raises(ImportError, match="rawpy"):
        io_utils.load_image(raw_path)


def test_preview_path_keeps_jpeg_and_converts_raw(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "rawpy", make_fake_rawpy(Image.new("RGB", (3000, 2000), "blue")))
    jpeg_path = tmp_path / "a.jpg"
    Image.new("RGB", (10, 10)).save(jpeg_path)
    raw_path = tmp_path / "P1.RW2"
    raw_path.write_bytes(b"fake raw")
    cache_dir = tmp_path / "cache"

    # A JPEG is shown as is; a RAW file gets a small JPEG preview in the cache.
    assert io_utils.preview_path(jpeg_path, cache_dir) == jpeg_path
    preview = io_utils.preview_path(raw_path, cache_dir, max_size=500)
    assert preview.parent == cache_dir and preview.suffix == ".jpg"
    assert max(Image.open(preview).size) == 500
    assert raw_path.read_bytes() == b"fake raw"  # the original is untouched
    assert io_utils.preview_path(raw_path, cache_dir, max_size=500) == preview  # reused


def test_heic_roundtrip(tmp_path):
    pytest.importorskip("pillow_heif")
    heic_path = tmp_path / "IMG_0001.HEIC"

    # Encode the test photo in a fresh Python process. The HEVC encoder bundled
    # with pillow-heif crashes when OpenCV is already loaded (other tests import
    # it). The app itself only decodes HEIC, which works fine next to OpenCV.
    encode_script = (
        "import sys, pillow_heif; from PIL import Image; "
        "pillow_heif.register_heif_opener(); "
        "Image.new('RGB', (64, 48), 'green').save(sys.argv[1], format='HEIF')"
    )
    subprocess.run([sys.executable, "-c", encode_script, str(heic_path)], check=True)

    image = io_utils.load_image(heic_path)
    assert image.size == (64, 48) and image.mode == "RGB"


def save_jpeg_with_orientation(path: Path, size: tuple[int, int], orientation: int) -> None:
    """Save a JPEG whose EXIF tag says how the camera was turned."""
    exif = Image.Exif()
    exif[0x0112] = orientation  # 0x0112 is the EXIF "Orientation" tag
    Image.new("RGB", size, "gray").save(path, format="JPEG", exif=exif)


def test_max_size_shrinks_but_remembers_the_full_size(tmp_path):
    photo_path = tmp_path / "big.jpg"
    Image.new("RGB", (2000, 1000), "gray").save(photo_path)

    image = io_utils.load_image(photo_path, max_size=500)

    assert max(image.size) <= 500
    assert io_utils.original_size(image) == (2000, 1000)


def test_without_max_size_the_image_is_full_size(tmp_path):
    photo_path = tmp_path / "photo.png"
    Image.new("RGB", (300, 200), "gray").save(photo_path)

    image = io_utils.load_image(photo_path)

    assert image.size == (300, 200)
    assert io_utils.original_size(image) == (300, 200)


def test_exif_rotation_turns_the_full_size_too(tmp_path):
    # Orientation 6 = turned 90 degrees, so stored width and height swap when upright.
    landscape_stored = tmp_path / "portrait.jpg"
    portrait_stored = tmp_path / "landscape.jpg"
    save_jpeg_with_orientation(landscape_stored, (1600, 800), orientation=6)
    save_jpeg_with_orientation(portrait_stored, (800, 1600), orientation=6)

    upright_portrait = io_utils.load_image(landscape_stored, max_size=400)
    upright_landscape = io_utils.load_image(portrait_stored, max_size=400)

    assert upright_portrait.width < upright_portrait.height
    assert io_utils.original_size(upright_portrait) == (800, 1600)
    assert upright_landscape.width > upright_landscape.height
    assert io_utils.original_size(upright_landscape) == (1600, 800)


def test_scale_box_to_original(tmp_path):
    photo_path = tmp_path / "big.jpg"
    Image.new("RGB", (2000, 1000), "gray").save(photo_path)
    image = io_utils.load_image(photo_path, max_size=500)
    scale = 2000 / image.width

    box = io_utils.scale_box_to_original((10, 20, image.width, image.height), image)

    assert box == (round(10 * scale), round(20 * scale), 2000, 1000)
