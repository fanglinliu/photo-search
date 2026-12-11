import hashlib
import json
import os
import tempfile
from pathlib import Path
from threading import Lock

import torch
from PIL import Image, ImageOps
from torch.nn.functional import normalize


ROOT = Path(__file__).resolve().parent
MODEL_ID = "google/siglip2-base-patch16-224"
MODEL_REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"
INDEX_VERSION = 1
BATCH_SIZE = 8
RESULT_LIMIT = 20
# This cutoff is tuned for the pinned model and gallery.
MIN_SIMILARITY = 0.07
LOCAL_MODEL = ROOT / ".photo-search" / f"siglip2-{MODEL_REVISION}"


class SiglipEncoder:
    def __init__(self):
        from transformers import AutoTokenizer, SiglipImageProcessor, SiglipModel

        torch.set_num_threads(min(4, os.cpu_count() or 1))
        source = MODEL_ID
        options = {"revision": MODEL_REVISION, "token": False}
        if (LOCAL_MODEL / "model.safetensors").is_file():
            source = str(LOCAL_MODEL)
            options = {"local_files_only": True}
        self.image_processor = SiglipImageProcessor.from_pretrained(source, **options)
        self.tokenizer = AutoTokenizer.from_pretrained(source, use_fast=True, **options)
        self.model = SiglipModel.from_pretrained(source, use_safetensors=True, **options).eval()
        self.dimensions = self.model.config.vision_config.hidden_size
        self.text_lock = Lock()

    @torch.inference_mode()
    def encode_images(self, paths):
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(ImageOps.exif_transpose(image).convert("RGB"))

        inputs = self.image_processor(images=images, return_tensors="pt")
        return self.model.get_image_features(**inputs).float()

    @torch.inference_mode()
    def encode_text(self, query):
        with self.text_lock:
            inputs = self.tokenizer(
                [query.lower()], padding="max_length", truncation=True,
                max_length=self.model.config.text_config.max_position_embeddings,
                return_tensors="pt",
            )
            return self.model.get_text_features(**inputs)[0].float()


class SemanticSearch:
    def __init__(self, public_dir=ROOT / "public", cache_path=ROOT / ".photo-search" / "image-embeddings.json", *, encoder=None):
        self.photos = json.loads((public_dir / "photos.json").read_text(encoding="utf-8"))
        if not self.photos or len({photo["id"] for photo in self.photos}) != len(self.photos):
            raise ValueError("Photo catalog must contain unique IDs")

        image_dir = (public_dir / "images").resolve()
        paths = [(public_dir / photo["src"]).resolve() for photo in self.photos]
        if any(not path.is_relative_to(image_dir) or not path.is_file() for path in paths):
            raise ValueError("Photo catalog references a missing or invalid image")

        self.encoder = encoder if encoder is not None else SiglipEncoder()
        fingerprint = self._fingerprint(paths)
        vectors = self._read_index(cache_path, fingerprint)
        if vectors is None:
            print(f"Indexing {len(paths)} photos…", flush=True)
            batches = [self.encoder.encode_images(paths[start:start + BATCH_SIZE]) for start in range(0, len(paths), BATCH_SIZE)]
            vectors = normalize(torch.cat(batches), dim=1)
            self._write_index(cache_path, fingerprint, vectors)
        self.vectors = vectors

    def _fingerprint(self, paths):
        ids = [photo["id"] for photo in self.photos]
        prefix = json.dumps([INDEX_VERSION, MODEL_ID, MODEL_REVISION, ids]).encode("utf-8")
        digest = hashlib.sha256(prefix)
        for path in paths:
            with path.open("rb") as image:
                digest.update(hashlib.file_digest(image, "sha256").digest())
        return digest.hexdigest()

    def _read_index(self, path, fingerprint):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload["fingerprint"] != fingerprint:
                return None
            vectors = torch.tensor(payload["vectors"], dtype=torch.float32)
            if vectors.shape == (len(self.photos), self.encoder.dimensions) and torch.isfinite(vectors).all():
                return vectors
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, OverflowError):
            pass
        return None

    @staticmethod
    def _write_index(path, fingerprint, vectors):
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            try:
                json.dump({"fingerprint": fingerprint, "vectors": vectors.tolist()}, output, separators=(",", ":"))
                output.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)

    @torch.inference_mode()
    def search(self, query, category):
        query_vector = normalize(self.encoder.encode_text(query), dim=0)
        scores = self.vectors @ query_vector
        ranked = torch.argsort(scores, descending=True, stable=True).tolist()
        ids = [
            self.photos[index]["id"] for index in ranked
            if scores[index] >= MIN_SIMILARITY and category in ("All", self.photos[index]["category"])
        ]
        return ids[:RESULT_LIMIT]
