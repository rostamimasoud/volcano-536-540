"""Failure cases for the metadata checker. All edits are in memory."""
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("checker", Path(__file__).with_name("check_repository.py"))
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class MetadataTests(unittest.TestCase):
    def test_selection_paths(self):
        for name in ("plates/Fig1.pdf", "monochrome/FigS6.pdf"):
            checker.safe("paper1/" + name)
        for name in ("plates/Fig6.pdf", "plates/FigS7.pdf", "paper.pdf", "plates/D01.pdf", "plates/Fig0.pdf"):
            with self.assertRaises(ValueError):
                checker.safe("paper1/" + name)

    def test_selection_boundaries(self):
        import json
        files = checker.parse_manifest((checker.ROOT / checker.MANIFEST).read_text(encoding="utf-8"))
        meta = {k: json.loads((checker.ROOT / k).read_text(encoding="utf-8"))
                for k in ("paper1/selection.json", "catalog/figures.json")}
        checker.selection(files, meta)
        bad = dict(files)
        bad["paper1/plates/FigS5.pdf"] = files["figures/FigS5/figure.pdf"]
        with self.assertRaisesRegex(ValueError, "Selected output"):
            checker.selection(bad, meta)
        meta["paper1/selection.json"]["vertical_diagnostic"] = "TEMPERATURE"
        with self.assertRaisesRegex(ValueError, "Selection scope"):
            checker.selection(files, meta)
        meta["paper1/selection.json"]["vertical_diagnostic"] = "EVA_H_EXTINCTION"
        real_rows = checker.rows

        def reversed_years(name):
            result = real_rows(name)
            if name == "paper1/history.csv":
                next(x for x in result if x["id"] == "E1")["difference_order"] = "540-536"
            return result

        with patch.object(checker, "rows", side_effect=reversed_years), \
             self.assertRaisesRegex(ValueError, "Historical use E1"):
            checker.selection(files, meta)

    def test_archive_pdf_scope(self):
        checker.safe("archive/climate/figures/D01.pdf")
        for name in ("paper", "E1", "D04", "S08", "C4"):
            with self.assertRaises(ValueError):
                checker.safe("archive/climate/figures/" + name + ".pdf")

    def test_archived_contrast(self):
        real_rows = checker.rows

        def wrong_order(name):
            items = real_rows(name)
            if name == "archive/climate/redraw.csv":
                next(r for r in items if r["id"] == "E1")["difference_order"] = "540-536"
            return items

        files = checker.parse_manifest((checker.ROOT / checker.MANIFEST).read_text(encoding="utf-8"))
        with patch.object(checker, "rows", side_effect=wrong_order), \
             self.assertRaisesRegex(ValueError, "Archive contrast E1"):
            checker.historical_figures(files)

    def test_redraw_scope(self):
        checker.safe("archive/redraw_v1/figures/E1.pdf")
        checker.safe("archive/redraw_v1/monochrome/D01.pdf")
        for path in ("figures/D04.pdf", "monochrome/S08.pdf", "paper.pdf", "draft/D01.pdf"):
            with self.assertRaises(ValueError):
                checker.safe("archive/redraw_v1/" + path)

    def test_redraw_integrity(self):
        import json
        name = "archive/redraw_v1/provenance.json"
        files = checker.parse_manifest((checker.ROOT / checker.MANIFEST).read_text(encoding="utf-8"))
        meta = {name: json.loads((checker.ROOT / name).read_text(encoding="utf-8"))}
        checker.climate_redraws(files, meta)
        altered = dict(files)
        altered["archive/redraw_v1/monochrome/E1.pdf"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Redraw hash"):
            checker.climate_redraws(altered, meta)
        meta[name]["figures"]["D01"]["grid_panels"][0]["clipped"] = 1
        with self.assertRaisesRegex(ValueError, "Redraw grid D01"):
            checker.climate_redraws(files, meta)

    def test_invalid_paths(self):
        for path in ("../escaped", "docs/../../escaped", "/file", "Z:drive-relative", "private_review/test",
                     ".env.test", "paper.tex", "paper.pdf", "run.nc", "src/file.key", "data/out.npz"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                checker.safe(path)

    def test_duplicate_or_recursive_manifest(self):
        line = "0" * 64 + "  "
        for text in (line + "file\n" + line + "file", line + checker.MANIFEST, "bad  file"):
            with self.assertRaises(ValueError):
                checker.parse_manifest(text)

    def test_unlisted_tracked_file(self):
        with self.assertRaisesRegex(ValueError, "coverage"):
            checker.same({"README.md", "extra.csv"}, {"README.md"}, "Git")

    def test_changed_payload(self):
        expected = checker.parse_manifest((checker.ROOT / checker.MANIFEST).read_text(encoding="utf-8"))
        first = sorted(expected)[0]
        expected[first] = "0" * 64
        with patch.object(checker, "git_files", return_value=None), \
             patch.object(checker, "parse_manifest", return_value=expected), \
             self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            checker.run()

    def test_links(self):
        for link in ("missing.csv", "index.md#missing", "../Index.md", "../index.md"):
            docs = {"index.md": f"[go]({link})"}
            with self.subTest(link=link), self.assertRaises(ValueError):
                checker.check_links(docs, set(docs))
        docs = {"index.md": '[go](#eq01)\n<a id="eq01"></a>\n[plot](checksums.sha256)'}
        self.assertEqual(checker.check_links(docs, set(docs) | {checker.MANIFEST}), 2)

    def test_field_dictionary(self):
        asset = checker.keyed(checker.rows("catalog/climate_assets.csv"), "id")["C14"]
        fields = [d for d in checker.rows("catalog/climate_fields.csv") if d["dataset"] == "C14"]
        fields[0]["column"] = "wrong_name"
        with patch.object(checker, "rows", return_value=fields), \
             self.assertRaisesRegex(ValueError, "Column dictionary"):
            checker.inspect_tables({asset["repository_file"]: asset["sha256"]}, {"C14": asset}, "memory")

    def test_reference_digest(self):
        row = checker.rows("catalog/figure_inputs.csv")[0]
        row["sha256"] = "0" * 64
        datasets = checker.keyed(checker.rows("catalog/datasets.csv"), "id")
        with self.assertRaisesRegex(ValueError, "sha256"):
            checker.check_reference(row, datasets)

    def setUp(self):
        self.panels = checker.rows("catalog/diagnostic_inputs.csv")
        self.assets = checker.keyed(checker.rows("catalog/climate_assets.csv"), "id")
        self.source = {k: checker.rows(self.assets[k]["repository_file"]) for k in ("C14", "C15", "C16")}

    def test_archived_budget_in_place_of_fixed_profile(self):
        self.panels[2]["id"] = "C13"
        with self.assertRaisesRegex(ValueError, "mapping"):
            checker.check_panels(self.panels, self.assets, self.source)

    def test_wrong_season_or_domain(self):
        for selection in ("period=JJA and region=NHET", "period=ANNUAL and region=GLOBAL"):
            self.panels[3]["selection"] = selection
            with self.assertRaisesRegex(ValueError, "selection"):
                checker.check_panels(self.panels, self.assets, self.source)

    def test_implicit_band_axis(self):
        self.source["C15"].reverse()
        with self.assertRaisesRegex(ValueError, "band order"):
            checker.check_panels(self.panels, self.assets, self.source)

    def test_duplicate_annual_key(self):
        data = self.source["C16"]
        data.append(next(r for r in data if r["region"] == "GLOBAL" and r["period"] == "ANNUAL"))
        with self.assertRaisesRegex(ValueError, "annual keys"):
            checker.check_panels(self.panels, self.assets, self.source)


if __name__ == "__main__":
    unittest.main()
