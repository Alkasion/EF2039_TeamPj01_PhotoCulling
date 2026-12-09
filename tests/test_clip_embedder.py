"""Tests for the program-wide CLIP instance (no model weights needed)."""

from photocull.models import clip_embedder


def test_shared_embedder_is_created_once(monkeypatch):
    """Every caller gets the same instance, and the model is loaded only once."""
    created = []

    class FakeClipEmbedder:
        def __init__(self) -> None:
            created.append(self)

    monkeypatch.setattr(clip_embedder, "ClipEmbedder", FakeClipEmbedder)
    monkeypatch.setattr(clip_embedder, "_shared_clip_embedder", None)

    first = clip_embedder.get_shared_clip_embedder()
    second = clip_embedder.get_shared_clip_embedder()

    assert first is second
    assert len(created) == 1


def test_failed_load_is_retried_next_time(monkeypatch):
    """A failed download is not cached, so a later call can still succeed."""
    attempts = []

    class FlakyClipEmbedder:
        def __init__(self) -> None:
            attempts.append(1)
            if len(attempts) == 1:
                raise OSError("no internet")

    monkeypatch.setattr(clip_embedder, "ClipEmbedder", FlakyClipEmbedder)
    monkeypatch.setattr(clip_embedder, "_shared_clip_embedder", None)

    try:
        clip_embedder.get_shared_clip_embedder()
    except OSError:
        pass
    embedder = clip_embedder.get_shared_clip_embedder()

    assert isinstance(embedder, FlakyClipEmbedder)
    assert len(attempts) == 2
