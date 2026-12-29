from pathlib import Path
import unittest
from build_site import build


class PublicData(unittest.TestCase):
    def test_public_data_matches_reports(self):
        saved = Path(__file__).resolve().parent / 'docs' / 'data.js'
        self.assertEqual(saved.read_text(), build(), 'Refresh with python build_site.py')
