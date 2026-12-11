import json
import os
import tempfile
import unittest
from pathlib import Path

import torch

from semantic_search import SemanticSearch


class FakeEncoder:
    dimensions = 2

    def __init__(self):
        self.image_batches = []

    def encode_images(self, paths):
        self.image_batches.append([path.name for path in paths])
        vectors = {"lake.jpg": [8.0, 0.0], "palace.jpg": [1.0, 1.0], "bird.jpg": [0.0, 3.0]}
        return torch.tensor([vectors[path.name] for path in paths])

    def encode_text(self, query):
        vectors = {"water reflection": [2.0, 0.1], "bird in flight": [0.0, 4.0], "school bus": [-1.0, -1.0]}
        return torch.tensor(vectors[query])


class SemanticSearchTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.public = root / "public"
        self.cache = root / "cache" / "image-embeddings.json"
        images = self.public / "images"
        images.mkdir(parents=True)
        photos = []
        for name, category in [("lake", "Nature"), ("palace", "Architecture"), ("bird", "Wildlife")]:
            (images / f"{name}.jpg").write_bytes(name.encode())
            photos.append({"id": name, "category": category, "src": f"images/{name}.jpg"})
        (self.public / "photos.json").write_text(json.dumps(photos), encoding="utf-8")

    def make_search(self, encoder):
        return SemanticSearch(public_dir=self.public, cache_path=self.cache, encoder=encoder)

    def test_ranks_image_embeddings_by_cosine_similarity(self):
        search = self.make_search(FakeEncoder())
        self.assertEqual(search.search("water reflection", "All"), ["lake", "palace"])
        self.assertEqual(search.search("bird in flight", "All"), ["bird", "palace"])

    def test_applies_category_before_returning_ranked_results(self):
        search = self.make_search(FakeEncoder())
        self.assertEqual(search.search("bird in flight", "Wildlife"), ["bird"])
        self.assertEqual(search.search("water reflection", "Wildlife"), [])

    def test_returns_no_results_when_all_images_are_below_cutoff(self):
        search = self.make_search(FakeEncoder())
        self.assertEqual(search.search("school bus", "All"), [])

    def test_reuses_cached_image_vectors(self):
        self.make_search(FakeEncoder())
        encoder = FakeEncoder()
        search = self.make_search(encoder)
        self.assertEqual(encoder.image_batches, [])
        self.assertEqual(search.search("water reflection", "All")[0], "lake")

    def test_rebuilds_index_when_image_content_changes(self):
        self.make_search(FakeEncoder())
        (self.public / "images" / "lake.jpg").write_bytes(b"updated photo")
        encoder = FakeEncoder()
        self.make_search(encoder)
        self.assertEqual(encoder.image_batches, [["lake.jpg", "palace.jpg", "bird.jpg"]])

    def test_recovers_from_an_invalid_index(self):
        self.make_search(FakeEncoder())
        self.cache.write_text("{}", encoding="utf-8")
        encoder = FakeEncoder()
        search = self.make_search(encoder)
        self.assertTrue(encoder.image_batches)
        self.assertEqual(search.search("water reflection", "All")[0], "lake")


@unittest.skipUnless(os.environ.get("PHOTO_SEARCH_TEST_MODEL") == "1", "requires the local retrieval model")
class GalleryRetrievalTests(unittest.TestCase):
    def test_chinese_queries_retrieve_the_right_subjects(self):
        search = SemanticSearch()
        for query in ("乌龟", "海龜"):
            with self.subTest(query=query):
                results = search.search(query, "All")
                self.assertEqual(results[:1], ["green-sea-turtle"])
                self.assertNotIn("ice-cream", results)
        self.assertEqual(search.search("冰淇淋", "All")[:1], ["ice-cream"])
