"""CLIP image/text embedder built on the OpenCLIP library.

CLIP maps images and texts into the same vector space: pictures (and
sentences) with a similar meaning get vectors that point in a similar
direction. PhotoCull uses this in two places:

* duplicates - two burst shots of the same scene have nearly identical image
  vectors, so a high cosine similarity marks them as near duplicates
* privacy    - comparing an image vector with text vectors such as
  "a screenshot" gives zero-shot classification without any training

torch and open_clip are imported inside the class, not at the top of the file,
so the rest of the app can be imported on machines without these libraries.
Creating a ``ClipEmbedder`` there raises ImportError, which callers can catch.

Written for torch 2.2 and open_clip_torch 2.24. The pretrained weights are
downloaded automatically the first time the model is created.
"""

from itertools import batched

import numpy as np
from PIL import Image

# The standard CLIP model: a good balance of speed and accuracy on a laptop.
MODEL_NAME = "ViT-B-32"
PRETRAINED_WEIGHTS = "openai"


class ClipEmbedder:
    """An ``ImageTextEmbedder`` (see photocull.models.base) backed by OpenCLIP."""

    def __init__(self, batch_size: int = 16) -> None:
        """Load the model onto the best available device.

        ``batch_size`` is how many images or texts go through the model at once.
        """
        # Lazy imports: these raise ImportError when the libraries are missing.
        import open_clip
        import torch

        self.torch = torch
        self.batch_size = batch_size

        # Choose the fastest device: NVIDIA GPU, then Apple GPU, then CPU.
        if torch.cuda.is_available():
            self.device = "cuda"
        elif torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        # Load the network, its matching image preprocessing and its tokenizer.
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            MODEL_NAME, pretrained=PRETRAINED_WEIGHTS, device=self.device
        )
        self.tokenizer = open_clip.get_tokenizer(MODEL_NAME)

        # Inference mode: switches off training-only behaviour such as dropout.
        self.model.eval()

    def embed_images(self, images: list[Image.Image]) -> np.ndarray:
        """Return L2-normalised image embeddings with shape (N, D), dtype float32."""
        torch = self.torch
        batch_embeddings = []

        # no_grad: we only run the model forward, so gradients are not needed.
        with torch.no_grad():
            # itertools.batched (Python 3.12) yields tuples of at most batch_size items.
            for batch_images in batched(images, self.batch_size):
                # Resize / crop / normalise each image and stack into one tensor.
                pixel_batch = torch.stack(
                    [self.preprocess(image.convert("RGB")) for image in batch_images]
                ).to(self.device)

                features = self.model.encode_image(pixel_batch)
                batch_embeddings.append(self._to_normalised_numpy(features))

        return self._join_batches(batch_embeddings)

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised text embeddings with shape (N, D), dtype float32."""
        torch = self.torch
        batch_embeddings = []

        with torch.no_grad():
            for batch_texts in batched(texts, self.batch_size):
                # The tokenizer turns the sentences into fixed-length id tensors.
                token_batch = self.tokenizer(list(batch_texts)).to(self.device)

                features = self.model.encode_text(token_batch)
                batch_embeddings.append(self._to_normalised_numpy(features))

        return self._join_batches(batch_embeddings)

    def _to_normalised_numpy(self, features) -> np.ndarray:
        """Scale every row to length 1 and convert the tensor to a numpy array."""
        # With unit-length rows, a dot product equals the cosine similarity.
        normalised = features / features.norm(dim=-1, keepdim=True)
        return normalised.float().cpu().numpy().astype(np.float32)

    def _join_batches(self, batch_embeddings: list[np.ndarray]) -> np.ndarray:
        """Stack the per-batch arrays into one (N, D) array."""
        # An empty input still returns a well-formed array with zero rows.
        if not batch_embeddings:
            return np.zeros((0, self.model.visual.output_dim), dtype=np.float32)
        return np.concatenate(batch_embeddings)


# Loading CLIP takes seconds, so the app keeps one instance and reuses it for
# every duplicate scan.
_shared_clip_embedder: ClipEmbedder | None = None


def get_shared_clip_embedder() -> ClipEmbedder:
    """Return the program-wide CLIP embedder, creating it on first use."""
    global _shared_clip_embedder
    if _shared_clip_embedder is None:
        _shared_clip_embedder = ClipEmbedder()
    return _shared_clip_embedder
