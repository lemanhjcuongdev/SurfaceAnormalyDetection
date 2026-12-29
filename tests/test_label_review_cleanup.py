import importlib.util
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_label_audit_set.py"
spec = importlib.util.spec_from_file_location("build_label_audit_set", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ReviewSiteCleanupTest(unittest.TestCase):
    def test_only_original_generator_outputs_are_removed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            site, template = root / "site", root / "template"
            site.mkdir(); template.mkdir()
            (template / "index.html").write_text("template", encoding="utf8")
            (site / "index.html").write_text("old", encoding="utf8")
            (site / "items.json").write_text("old", encoding="utf8")
            (site / "img").mkdir(); (site / "img" / "old.jpg").write_bytes(b"old")
            (site / "ex").mkdir()
            (site / "v2").mkdir(); (site / "v2" / "index.html").write_text("new", encoding="utf8")
            (site / "other").mkdir(); (site / "other" / "keep.txt").write_text("keep", encoding="utf8")
            module.clean_generated_site_files(site, template)
            for name in ("index.html", "items.json", "img", "ex"):
                self.assertFalse((site / name).exists(), name)
            self.assertEqual((site / "v2" / "index.html").read_text(encoding="utf8"), "new")
            self.assertEqual((site / "other" / "keep.txt").read_text(encoding="utf8"), "keep")


if __name__ == "__main__":
    unittest.main()
