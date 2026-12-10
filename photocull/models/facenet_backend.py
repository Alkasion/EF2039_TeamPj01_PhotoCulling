"""Face detection and identity embedding with facenet-pytorch.

What it does
------------
``FacenetBackend`` implements the ``FaceBackend`` protocol with two pretrained
models from the ``facenet-pytorch`` package:

* MTCNN finds the faces in a photo (box + probability that it is a face) and
  cuts out an aligned 160x160 crop of each one.
* InceptionResnetV1 (trained on VGGFace2) turns each crop into a 512-number
  identity vector. Two photos of the same person give vectors that point in
  almost the same direction, which is what the clustering step relies on.

Why the imports are inside the class
------------------------------------
torch and facenet-pytorch are large optional dependencies. Importing them only
when a ``FacenetBackend`` is created means the rest of PhotoCull (and the unit
tests) can be imported on a machine without them.

Privacy rule: the embeddings are biometric data. They are returned to the
caller in memory and never written to disk. Inference runs on the local
machine; the only network access is the one-time download of the pretrained
weights by facenet-pytorch (no photo is ever uploaded).
"""

import numpy as np
from PIL import Image

from photocull.types import BoundingBox


class FacenetBackend:
    """MTCNN face detector + InceptionResnetV1 identity embedder."""

    def __init__(self, device: str | None = None) -> None:
        """Load both models onto ``device`` (chosen automatically when None)."""
        # Import lazily and explain how to fix a missing installation.
        try:
            import torch
            from facenet_pytorch import MTCNN, InceptionResnetV1
        except ImportError as error:
            raise ImportError(
                "Face clustering needs the 'facenet-pytorch' package (it also installs "
                "torch). Install it with: pip install facenet-pytorch"
            ) from error

        # Prefer an NVIDIA GPU, otherwise use the CPU. Apple "mps" is not used
        # on purpose: MTCNN is unreliable on mps, so Macs fall back to the CPU.
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        self.torch = torch
        self.device = device

        # keep_all=True returns every face in the photo, not only the largest.
        self.detector = MTCNN(keep_all=True, device=device)

        # eval() switches the network to inference mode (fixed batch-norm, no dropout).
        self.embedder = InceptionResnetV1(pretrained="vggface2").eval().to(device)

    def detect_and_embed(
        self, image: Image.Image
    ) -> list[tuple[BoundingBox, float, np.ndarray]]:
        """Return one (box, confidence, L2-normalised embedding) per detected face.

        The box is (left, top, right, bottom) in whole pixels, clipped to the
        image. The embedding is a float32 vector with 512 values and length 1.
        """
        # no_grad: we only run the models, so gradients would waste memory.
        with self.torch.no_grad():
            # Step 1: find the faces. Both results are None when there is no face.
            raw_boxes, probabilities = self.detector.detect(image)
            if raw_boxes is None:
                return []

            # Step 2: round the boxes to whole pixels inside the image, and
            # remember which faces still have a non-empty box afterwards.
            clipped_boxes: list[BoundingBox] = []
            kept_indices: list[int] = []
            for face_index, (left, top, right, bottom) in enumerate(raw_boxes):
                clipped_box = (
                    max(0, int(round(left))),
                    max(0, int(round(top))),
                    min(image.width, int(round(right))),
                    min(image.height, int(round(bottom))),
                )
                if clipped_box[2] > clipped_box[0] and clipped_box[3] > clipped_box[1]:
                    clipped_boxes.append(clipped_box)
                    kept_indices.append(face_index)
            if not kept_indices:
                return []

            # Step 3: cut out the aligned, normalised 160x160 face crops:
            # a tensor with shape (number of faces, 3, 160, 160).
            face_crops = self.detector.extract(image, raw_boxes[kept_indices], save_path=None)

            # Step 4: embed all crops in one batch: shape (number of faces, 512).
            embeddings = self.embedder(face_crops.to(self.device)).cpu().numpy()

        # Step 5: make every embedding exactly unit length (L2 norm = 1), so
        # cosine distance between faces behaves as the clustering expects.
        embeddings = embeddings.astype(np.float32)
        embeddings /= np.linalg.norm(embeddings, axis=1, keepdims=True)

        return [
            (clipped_box, float(probabilities[face_index]), embedding)
            for clipped_box, face_index, embedding in zip(clipped_boxes, kept_indices, embeddings)
        ]
