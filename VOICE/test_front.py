"""Check each guided instruction against the frozen shelf and preserve existing recording IDs."""
import unittest
from .curriculum import FRONT, FRONT_GROUP, SECTIONS, PROMPTS
from .tracks import verified_index
from VLA.reader_inputs import ROOT, manifest_default, verify_views, Shelf, read
from VLA.reader_language import extract, Reader


class FrontPractice(unittest.TestCase):
    def test_prompts_match_users_view(self):
        scene = manifest_default()
        verify_views(scene, ROOT / "shelf_views")
        index = verified_index()
        shelf = Shelf(read(scene), index["paused"])
        reader = Reader(shelf, None)
        self.assertEqual(SECTIONS.index(FRONT_GROUP), 227)
        self.assertEqual(len(set(n for n, _, _, _ in FRONT)), len(FRONT))
        for i, (number, x, y, text) in enumerate(FRONT):
            with self.subTest(text=text):
                self.assertEqual(PROMPTS[227 + i], text)
                self.assertTrue(0 < x < 2560 and 0 < y < 1440)
                query, error = extract(text, shelf)
                self.assertIsNone(error)
                self.assertEqual(query.rack, "bookshelf_west")
                self.assertTrue(query.level and query.color)
                candidates, error = reader.locate(query)
                self.assertIsNone(error)
                name = f"object_{number:03}"
                self.assertEqual([b["name"] for b in candidates], [name])
                self.assertIn(name, index["tracks"])
