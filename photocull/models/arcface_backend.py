"""Local SCRFD detection and ArcFace embeddings via InsightFace buffalo_l."""
from __future__ import annotations
import numpy as np
from PIL import Image
from photocull.types import BoundingBox


class ArcFaceBackend:
    def __init__(self, min_face_size: int = 40, min_sharpness: float = 25.0):
        try:
            import cv2
            from insightface.app import FaceAnalysis
        except ImportError as error:
            raise ImportError('Install the ArcFace dependencies: python -m pip install -r requirements-arcface.txt') from error
        self.cv2 = cv2
        self.min_face_size = min_face_size
        self.min_sharpness = min_sharpness
        self.model = FaceAnalysis(name='buffalo_l', allowed_modules=['detection', 'recognition'], providers=['CPUExecutionProvider'])
        self.model.prepare(ctx_id=-1, det_thresh=0.5, det_size=(640, 640))

    def detect_and_embed(self, image: Image.Image) -> list[tuple[BoundingBox, float, np.ndarray]]:
        bgr = self.cv2.cvtColor(np.asarray(image.convert('RGB')), self.cv2.COLOR_RGB2BGR)
        results = []
        for face in self.model.get(bgr):
            x1, y1, x2, y2 = map(lambda x: int(round(float(x))), face.bbox)
            box = (max(0, x1), max(0, y1), min(image.width, x2), min(image.height, y2))
            l, t, r, b = box
            if min(r-l, b-t) < self.min_face_size:
                continue
            crop = bgr[t:b, l:r]
            gray = self.cv2.cvtColor(crop, self.cv2.COLOR_BGR2GRAY)
            sharpness = self.cv2.Laplacian(gray, self.cv2.CV_64F).var()
            if sharpness < self.min_sharpness or face.embedding is None:
                continue
            vector = np.asarray(face.embedding, dtype=np.float32)
            norm = np.linalg.norm(vector)
            if vector.shape != (512,) or not np.isfinite(vector).all() or not np.isfinite(norm) or norm <= 0:
                continue
            results.append((box, float(face.det_score), vector / norm))
        return results
