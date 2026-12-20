"""Inspect review metadata with Python 3.11+. No scientific modules or network calls."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import posixpath
import re
import stat
import subprocess
import sys
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "checksums.sha256"
PROTECTED = {".tex", ".bib", ".doc", ".docx", ".docm", ".rtf", ".odt", ".nc", ".nc4",
             ".npz", ".npy", ".xls", ".xlsx", ".grb", ".grib", ".zip", ".tar", ".gz",
             ".pem", ".key", ".p12", ".pfx", ".log", ".pyc", ".exe"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe(name):
    p = PurePosixPath(name)
    require(name and name == p.as_posix() and not p.is_absolute() and ".." not in p.parts
            and not re.search(r'[:\\\x00-\x1f]', name), f"Unsafe path {name!r}")
    require(p.suffix.lower() not in PROTECTED and not any(
        s.lower() in (".git", "private_review", "build", "__pycache__", ".ssh", "id_rsa", "id_ed25519")
        or s.lower().startswith(".env") for s in p.parts), f"Review excluded path {name}")
    if p.suffix.lower() == ".pdf":
        require(re.fullmatch(r'figures/FigS?\d+/figure\.pdf|climate/reference/b4/diagnostic\.pdf|'
                             r'archive/climate/figures/(D0[12357]|S0[1-7]|C[123])\.pdf'
                             r'|archive/redraw_v1/(figures|monochrome)/(D0[12357]|S0[1-7]|C[123]|E1)\.pdf'
                             r'|render/(plates|monochrome)/Fig([1-5]|S[1-6])\.pdf',
                             name), f"Unexpected PDF {name}")


def digest(name):
    safe(name)
    p = ROOT
    for part in PurePosixPath(name).parts:
        p /= part
        info = p.lstat()
        require(not stat.S_ISLNK(info.st_mode) and
                not getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT,
                f"Link or reparse point {name}")
    require(p.is_file() and p.resolve().is_relative_to(ROOT), f"Missing file {name}")
    with p.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def git_files():
    raw = subprocess.check_output(["git", "ls-files", "--stage", "-z"], cwd=ROOT)
    entries = {}
    for item in raw.decode("utf-8").split("\0"):
        if item:
            meta, path = item.split("\t", 1)
            mode, oid, stage = meta.split()
            require(mode == "100644" and stage == "0", f"Unexpected index mode or conflict {path}")
            entries[path] = oid
    return entries


def parse_manifest(text):
    expected = {}
    for line in text.splitlines():
        sha, _, name = line.partition("  ")
        safe(name)
        require(re.fullmatch("[a-f0-9]{64}", sha) and name not in expected and name != MANIFEST,
                f"Invalid or duplicate manifest entry {name}")
        expected[name] = sha
    require(expected, "Empty manifest")
    return expected


def same(actual, expected, label):
    diff = set(actual) ^ set(expected)
    require(not diff, f"{label} coverage differs at {sorted(diff)[:6]}")


def rows(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        header = reader.fieldnames
        require(header and all(header) and len(header) == len(set(header)), f"Header {name}")
        data = list(reader)
        require(data and all(None not in x and None not in x.values() for x in data), f"CSV shape {name}")
        return data


def keyed(records, key):
    result = {r[key]: r for r in records}
    require(len(records) == len(result) and "" not in result, f"Duplicate or missing {key}")
    return result


def inspect_tables(hashes, assets, dictionary):
    fields = {}
    for d in rows(dictionary):
        require(d["meaning"].strip() and d["unit_or_type"].strip(), f"Field description {d['column']}")
        fields.setdefault(d["dataset"], []).append(d)
    same(fields, {k for k, r in assets.items() if r["repository_file"].endswith(".csv")}, dictionary)
    for key, r in assets.items():
        name = r["repository_file"]
        require(hashes.get(name) == r["sha256"] and r["purpose"].strip(), f"Asset {key} {name}")
        if key not in fields:
            require(not r["rows"] and not r["columns"], f"Unexpected CSV dimensions {key}")
            continue
        with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, strict=True)
            header = next(reader, [])
            require(header == [d["column"] for d in fields[key]] and len(set(header)) == len(header)
                    and len(header) == int(r["columns"]), f"Column dictionary {key}")
            empty = [0] * len(header)
            n = 0
            for n, values in enumerate(reader, 1):
                require(len(values) == len(header), f"Row width {key} record {n}")
                for i, s in enumerate(values):
                    if not s.strip():
                        empty[i] += 1
            require(n == int(r["rows"]), f"Record count {key}")
            require(empty == [int(d["empty_cells"]) for d in fields[key]], f"Empty cells {key}")
    return len(fields), sum(map(len, fields.values()))


def check_reference(row, assets):
    ref = assets[row["id"]]
    for key in ("repository_file", "sha256"):
        require(row[key] == ref[key], f"{row['figure']} panel {row['panel']} {row['id']} {key}")


def numbered(files, meta):
    datasets = keyed(rows("catalog/datasets.csv"), "id")
    mapped = keyed(list(datasets.values()), "repository_file")
    same(mapped, {p for p in files if p.startswith("data/") and p.endswith(".csv")}, "Data")
    tables, fields = inspect_tables(files, datasets, "catalog/fields.csv")
    links = rows("catalog/figure_inputs.csv")
    figures = meta["catalog/figures.json"]
    same(figures, {r["figure"] for r in links}, "Figure inputs")
    same(figures, "1 2 3 4 5 S1 S2 S3 S4 S5 S6".split(), "Numbered figures")
    same({"figures/Fig" + k for k in figures},
         {p.rsplit("/", 1)[0] for p in files if p.startswith("figures/") and p.count("/") > 1},
         "Figure directories")
    for k, fig in figures.items():
        prefix = f"figures/Fig{k}/"
        require(prefix + "README.md" in files and f"scripts/figures/plot_fig{k}.py" in files,
                f"Figure page or script {k}")
        require(prefix + "inputs.csv" in files, f"Missing figure input file {k}")
        local = rows(prefix + "inputs.csv")
        require(local == [v for v in links if v["figure"] == k], f"Figure input mismatch {k}")
        require([r["id"] for r in local] == fig["inputs"] and set(fig["table_context"]) <= datasets.keys(),
                f"Figure registry {k}")
        for r in local:
            check_reference(r, datasets)
        for ext in ("png", "pdf"):
            require(files.get(prefix + "figure." + ext) == fig[ext + "_sha256"], f"Figure {k} {ext}")
    reuse = keyed(rows("catalog/reuse.csv"), "id")
    same(reuse, datasets, "Reuse register")
    for key, item in reuse.items():
        require(item["release"] == "HOLD" and datasets[key]["release"] in ("AUTHOR_REVIEW", "RIGHTS_REVIEW"),
                f"Review status changed {key}")
        for tag, attr in (("direct_figures", "inputs"), ("context_figures", "table_context")):
            same(item[tag].split(), {k for k, f in figures.items() if key in f[attr]}, f"{key} {tag}")
    # T03 is checked as a precomputed input when recovering P02.
    sources = {"source_tools/targets.json": {"T01", "T03", "P02", "P39"},
               "source_tools/mpi_targets.json": {"P37", "P38"}}
    for source, expected in sources.items():
        same(meta[source], expected, source)
        for key, spec in meta[source].items():
            entry = datasets[key]
            require(spec["sha256"] == entry["sha256"] and
                    spec["file"] == PurePosixPath(entry["repository_file"]).name, f"Source target {key}")
    equations = keyed(rows("catalog/equations.csv"), "Equation_ID")
    anchors = re.findall(r'<a id="(eq\d+)">', (ROOT / "docs/equations.md").read_text(encoding="utf-8"))
    require(anchors == [f"eq{int(k):02d}" for k in equations], "Equation anchors")
    print(f"Numbered figures {len(figures)}, input links {len(links)}, tables {tables}, fields {fields}, "
          f"equation anchors {len(anchors)}, source digests 5 outputs + 1 input")


def check_panels(panels, assets, source):
    by_panel = keyed(panels, "panel")
    same(by_panel, "abcd", "B4 panels")
    for key, expected in zip("abcd", ("C14", "C15", "C16", "C16")):
        r = by_panel[key]
        require(r["figure"] == "B4" and r["id"] == expected
                and r["plot_code"] == "climate/plot_b4.py", f"B4 panel {key} mapping")
        check_reference(r, assets)
        data = source[expected]
        require(set(r["fields"].split()) <= data[0].keys(), f"B4 panel {key} columns")
        if key == "a":
            require(data[0]["pressure_hPa"] in ("0", "0.0"), "B4 profile boundary")
            count = len(data) - 1
        elif key == "b":
            for year in ("536", "540"):
                require([x["band"] for x in data if x["event"] == year] == list(map(str, range(1, 17))),
                        f"B4 implicit band order {year}")
            count = len(data)
        else:
            region = {"c": "GLOBAL", "d": "NHET"}[key]
            require(r["selection"] == f"period=ANNUAL and region={region}", f"B4 selection {key}")
            pairs = [(x["thermal"], x["event"]) for x in data
                     if x["period"] == "ANNUAL" and x["region"] == region]
            require(sorted(pairs) == [(v, y) for v in ("V1", "V2") for y in ("536", "540")],
                    f"B4 annual keys {key}")
            count = len(pairs)
        require(count == int(r["source_rows_used"]), f"B4 row selection {key}")


def diagnostics(files, meta):
    assets = keyed(rows("catalog/climate_assets.csv"), "id")
    mapped = keyed(list(assets.values()), "repository_file")
    same(mapped, {p for p in files if p.startswith("climate/reference/")}, "Climate assets")
    same(assets, {f"C{i:02d}" for i in range(1, 20)}, "Climate IDs")
    for key, r in assets.items():
        require(r["release"] == "HOLD" and r["related_code"] in files, f"Review scope or code {key}")
    tables, fields = inspect_tables(files, assets, "catalog/climate_fields.csv")
    source = {k: rows(v["repository_file"]) for k, v in assets.items() if v["rows"]}
    for key, status in (("C13", "ARCHIVED_PLACEMENT_FAILED"), ("C16", "FIXED_PROFILE_LW_ONLY")):
        require(assets[key]["scope"] == status and all(x["status"] == status for x in source[key]),
                f"Scope mismatch {key}")
    for key in ("C04", "C06", "C09"):
        require(meta[assets[key]["repository_file"]]["production_ready"] is False, f"Scope changed {key}")
    require(meta[assets["C09"]["repository_file"]]["runtime_tested"] is False, "B4 runtime scope changed")
    candidates = keyed(source["C10"], "file")
    expected = {f"{v}/{event}_H30/strat_aerosol_{band}_{year}.nc"
                for v in ("V1", "V2") for event in (536, 540)
                for year in (event - 1, event, event + 1) for band in ("ir", "sw")}
    same(candidates, expected, "Candidate records")
    for path, item in candidates.items():
        require(re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) and int(item["bytes"]) > 0,
                f"Candidate metadata {path}")
    panels = rows("catalog/diagnostic_inputs.csv")
    check_panels(panels, assets, source)
    print(f"Climate references {len(assets)}, tables {tables}, fields {fields}, B4 panels {len(panels)}, "
          f"external candidate records {len(candidates)} (metadata only)")


def historical_figures(files):
    """The image archive is disjoint from the active numbered figure registry."""
    base = "archive/climate/"
    inventory = keyed(rows(base + "redraw.csv"), "id")
    sources = keyed(rows(base + "inputs.csv"), "id")
    expected = set("D01 D02 D03 D05 D07 S01 S02 S03 S04 S05 S06 S07 C1 C2 C3 E1".split())
    same(inventory, expected, "Archived figure IDs")
    used, images = set(), set()
    for name, item in sources.items():
        require(item["location"] == "LOCAL_ONLY" and item["filename"] == PurePosixPath(item["filename"]).name
                and re.fullmatch("[0-9a-f]{64}", item["sha256"]), f"Archive source {name}")
    for key, row in inventory.items():
        scope = "CONTROL_BACKGROUND" if key.startswith("C") else "ARCHIVED_PLACEMENT_FAILED"
        require(row["release"] == "HOLD" and row["scope"] == scope, f"Archive scope {key}")
        transform = key in {"D01", "D05", "S04", "C1", "C3"}
        require(row["data_support"] == ("PLOT_TRANSFORM" if transform else "STORED_VALUES"),
                f"Archive support {key}")
        order = "540-536" if key in {"D01", "D02", "D05", "D07"} else "536-540" if key == "E1" else "none"
        require(row["difference_order"] == order, f"Archive contrast {key}")
        code = row["code_id"]
        wanted = "field construction only" if key == "E1" else "plot script"
        require(sources[code]["role"] == wanted and bool(row["lines"]), f"Archive script {key}")
        data_ids = row["input_ids"].split()
        require(data_ids and all(sources[k]["role"] in ("data", "QA") for k in data_ids)
                and row["fields"] and row["recipe"], f"Archive input mapping {key}")
        used.update(data_ids + [code])
        for ext in ("png", "pdf"):
            digest_text = row[ext + "_sha256"]
            if key == "E1" and ext == "pdf":
                require(not digest_text, "No European PDF in this version")
                continue
            path = f"{base}figures/{key}.{ext}"
            require(files.get(path) == digest_text, f"Archived image bytes {path}")
            images.add(path)
    same(used, sources, "Archive input IDs")
    expected_paths = images | {base + n for n in ("README.md", "inputs.csv", "redraw.csv")}
    same({p for p in files if p.startswith(base)}, expected_paths, "Historical archive")
    print(f"Archived plots {len(inventory)}, image files {len(images)}, local input records {len(used)}")


def climate_redraws(files, meta):
    """Validate the archived figure variants without loading any model data."""
    base = "archive/redraw_v1/"
    old = keyed(rows("archive/climate/redraw.csv"), "id")
    source = {r["id"]: r["sha256"] for r in rows("archive/climate/inputs.csv")
              if r["role"] in ("data", "QA")}
    qa = keyed(rows(base + "qa.csv"), "id")
    record = meta[base + "provenance.json"]
    same(qa, old, "Redraw IDs")
    same(record["figures"], old, "Redraw provenance")
    require(record["input_sha256"] == source and len(source) == 28, "Redraw input checksums")
    require(record["redraw_py_sha256"] == files[base + "redraw.py"], "Redraw script digest")
    expected = {base + f for f in ("README.md", "qa.csv", "provenance.json", "redraw.py")}
    inputs = {"D01": "F536 T540 PAIR", "C2": "C2QA", "C3": "XY CP06 CP07 CP08", "E1": "EU"}
    counts = {"D01": 4, "D02": 2, "D03": 3, "D05": 9, "D07": 2, "S02": 12,
              "S05": 2, "S06": 2, "E1": 3}
    maps = {"D01": 3, "D05": 9, "S01": 1, "S02": 12, "S05": 1, "S06": 2,
            "C1": 1, "C3": 1, "E1": 3}
    for key, item in qa.items():
        hist = old[key]
        prov = record["figures"][key]
        require(item["release"] == "HOLD" and item["scope"] == hist["scope"]
                and item["difference_order"] == hist["difference_order"], f"Redraw scope {key}")
        require(item["input_ids"] == inputs.get(key, hist["input_ids"])
                and item["input_ids"].split() == prov["plotted_inputs"]
                and hist["input_ids"].split() == prov["archival_register"]
                and set(prov["plotted_inputs"]) <= source.keys(), f"Redraw sources {key}")
        count = counts.get(key, 1)
        fields = prov["grid_panels"]
        require(int(item["panels"]) == count == len(prov["panel_rectangles_pt"])
                and item["alignment"] == ("PASS" if count > 1 else "SINGLE")
                and int(item["map_panels"]) == len(fields) == maps.get(key, 0)
                and item["clipped_cells"] == ("0" if fields else "NA")
                and item["pdf_checks_both"] == "PASS" and item["repeat_colour"] == "IDENTICAL",
                f"Redraw panel checks {key}")
        require(item["width_mm"] in ("89", "183") and 0 < int(item["height_mm"]) <= 170
                and item["dpi"] == ("600" if fields else "1200"), f"Redraw format {key}")
        for grid in fields:
            require(grid["shape"] == ([20, 31] if key == "E1" else [96, 192])
                    and grid["clipped"] == 0
                    and grid["scale"][0] <= grid["minimum"] <= grid["maximum"] <= grid["scale"][1]
                    and re.fullmatch("[0-9a-f]{64}", grid["sha256_f64"]), f"Redraw grid {key}")
        for fmt in ("png", "pdf", "svg", "mono"):
            path = base + (f"monochrome/{key}.pdf" if fmt == "mono" else f"figures/{key}.{fmt}")
            require(files.get(path) == item[fmt + "_sha256"], f"Redraw hash {path}")
            expected.add(path)
    same({p for p in files if p.startswith(base)}, expected, "Climate redraw exports")
    print(f"Climate redraws {len(qa)}, exports {len(qa) * 4}, gridded panels {sum(maps.values())}")


def selection(files, meta):
    """Enforce the current gallery and keep presentation and historical material separate."""
    base = "render/"
    keys = "1 2 3 4 5 S1 S2 S3 S4 S5 S6".split()
    letters = "abcde abcd abcdefg abc abc ab abcd abcd abcde abcd abc".split()
    roles = ("OBSERVATIONS CONDITIONAL_INVERSION MODEL_FIELDS PRIMARY_COMPARISON SCENARIO_TEST "
             "CHRONOLOGY INVERSION_CHECK OPTICAL_UNCERTAINTY AEROSOL_PROPERTIES FIXED_PROFILE_TEST "
             "INDEPENDENT_CONTEXT").split()
    fixed = dict(zip(("Fig" + k for k in keys), zip(letters, roles)))
    record = meta[base + "selection.json"]
    require(record["keys"] == keys and record["selection"] == "render"
            and [record[k] for k in ("main", "supplement", "archive")] == [5, 6, 16]
            and record["height_levels_hPa"] == [850, 500, 200, 100, 50, 10]
            and record["monthly_pairs_at_pressure"] == "NO_MATCHED_LOCAL_SET"
            and record["placement"] == "OFFLINE_ONLY"
            and record["radiation_scope"] == "FIXED_PROFILE_ABSORPTION"
            and record["vertical_diagnostic"] == "EVA_H_EXTINCTION"
            and record["climate_fields"] == "ARCHIVED_CONFIGURATION", "Selection scope")
    require(record["display_only"] == "figures/FigS5/figure.pdf"
            and record["display_sha256"] == files[record["display_only"]], "Presentation copy")
    require(record["land"] == meta["catalog/figures.json"]["1"]["land"], "Land cache hashes")
    for p in ("render/compose.py", "render/verify_values.py", "scripts/render.py"):
        require(p in record["code"], "Registered program " + p)
    for p, h in record["code"].items():
        require(files[p] == h and p.endswith(".py"), "Selected code " + p)
    reg = keyed(rows(base + "figures.csv"), "figure")
    proof = keyed(rows(base + "qa.csv"), "id")
    for tab in (reg, proof, record["source_inputs"]):
        same(tab, fixed, "Selection IDs")
    expected = {base + n for n in ("README.md", "legends.md", "scope.md", "compose.py", "verify_values.py",
                                    "history.csv", "figures.csv", "inputs.csv", "qa.csv", "selection.json")}
    refs = rows(base + "inputs.csv")
    assets = keyed(rows("catalog/datasets.csv") + rows("catalog/climate_assets.csv"), "id")
    require(len(refs) == 48 and len({r["id"] for r in refs}) == 41 and
            all(r["figure"] in fixed for r in refs), "Selected input coverage")
    legends = (ROOT / (base + "legends.md")).read_text(encoding="utf-8").split("\n## ")[1:]
    require(len(legends) == 11, "Legend count")
    for (name, (panels, role)), body in zip(fixed.items(), legends):
        k = name[3:]
        row, q, src = reg[name], proof[name], record["source_inputs"][name]
        require(row["section"] == ("SUPPLEMENT" if "S" in k else "MAIN") and row["role"] == role
                and row["origin"] == ("B4" if k == "S5" else name), "Reading scope " + name)
        require(row["panels"] == q["panels"] == panels and set(panels) == set(src["label_mm"]),
                "Panel letters " + name)
        title, text = body.strip().split("\n\n", 1)
        require(title == f'Fig. {k} | {row["title"]}' and text.startswith("**") and ".** " in text
                and 0 < len(text.split()) == int(row["legend_words"]) <= 300, "Legend " + name)
        prev = "climate/reference/b4/diagnostic.pdf" if k == "S5" else f"figures/{name}/figure.pdf"
        require(src["artwork"] == prev and files[prev] == src["artwork_sha256"], "Selected predecessor " + name)
        ref = [v for v in refs if v["figure"] == name]
        ids = set(src["direct_and_checked"])
        earlier = set(meta["catalog/figures.json"][k]["inputs"])
        if k == "S5":
            earlier = {"C14", "C15", "C16"}
        elif k in ("1", "S1"):
            earlier.add("T01")
        elif k == "5":
            earlier.add("T07")
        require(ids == earlier == {v["id"] for v in ref} == set(row["source_ids"].split())
                and set("".join(x["panels"] for x in ref)) == set(panels), "Selected inputs " + name)
        for v in ref:
            ident, path = v["id"], v["repository_file"]
            item = assets[ident]
            require(v["kind"] in {"CHECK", "DRAW", "LABEL"} and v["panels"] and v["purpose"]
                    and path == item["repository_file"] and v["sha256"] == item["sha256"] == files[path]
                    == src["direct_and_checked"][ident], "Selection provenance " + name + "/" + ident)
        require(q["width_mm"] == ("89" if k == "S1" else "183") and 0 < int(q["height_mm"]) <= 170
                and q["dpi"] == ("600" if k in ("1", "3", "S3", "S4") else "1200")
                and all(abs(int(q[px]) - int(q[mm]) * int(q["dpi"]) / 25.4) <= 1.05
                        for mm, px in (("width_mm", "px_width"), ("height_mm", "px_height")))
                and 5 <= float(q["min_text_pt"]) <= float(q["max_text_pt"]) <= 7
                and q["label_pt"] == "8" and int(q["mono_max_channel_spread"]) <= 1
                and bool(q["exception"]) == (k == "S6")
                and all(q[j] == "PASS" for j in ("alignment", "text_and_collision", "raster_agreement", "svg_text")),
                "Selection format " + name)
        for fmt in ("png", "pdf", "svg", "mono"):
            path = base + (f"monochrome/{name}.pdf" if fmt == "mono" else f"plates/{name}.{fmt}")
            expected.add(path)
            require(files[path] == q[fmt + "_sha256"], "Selected output " + path)
    same({k for k in files if k.startswith(base)}, expected, "Selected files")
    original = keyed(rows("archive/climate/redraw.csv"), "id")
    latest = keyed(rows("archive/redraw_v1/qa.csv"), "id")
    old = keyed(rows(base + "history.csv"), "id")
    same(old, original, "Historical figure scope")
    for k, r in old.items():
        use = {"C1": "CONTROL_BACKGROUND", "C2": "CONTROL_BACKGROUND", "C3": "CONTROL_UNIT_REVIEW"}
        require(r["role"] == use.get(k, "HISTORICAL_DIAGNOSTIC") and r["use"]
                and r["difference_order"] == original[k]["difference_order"] == latest[k]["difference_order"]
                and r["redraw_inputs"] == latest[k]["input_ids"]
                and r["redraw_pdf"] == f"archive/redraw_v1/figures/{k}.pdf"
                and r["original_png"] == f"archive/climate/figures/{k}.png"
                and files[r["redraw_pdf"]] == r["redraw_sha256"] == latest[k]["pdf_sha256"]
                and files[r["original_png"]] == r["original_sha256"] == original[k]["png_sha256"],
                "Historical use " + k)
    print("Paper 1 | 5 main, 6 supplementary, 44 panels, 48 links to 41 tables, 16 historical figures")


def check_links(docs, files):
    count = 0
    for page, text in docs.items():
        for link in re.findall(r"\]\(([^)\n]+)\)", text):
            if link.startswith(("https://", "http://", "mailto:")):
                continue
            name, _, anchor = unquote(link).partition("#")
            path = posixpath.normpath(posixpath.join(posixpath.dirname(page), name)) if name else page
            require(path in files, f"Broken link {page} -> {link}")
            if anchor:
                require(f'id="{anchor}"' in docs.get(path, ""), f"Broken anchor {page} -> {link}")
            count += 1
    return count


def run(refresh=False):
    digest(MANIFEST)
    index = git_files() if (ROOT / ".git").exists() else None
    if refresh:
        require(index and MANIFEST in index, "Refresh requires a Git checkout and tracked manifest")
        names = set(index) - {MANIFEST}
    else:
        expected = parse_manifest((ROOT / MANIFEST).read_text(encoding="utf-8"))
        names = set(expected)
        if index is not None:
            same(index, names | {MANIFEST}, "Manifest and Git index")
    essential = {"catalog/" + name + ".csv" for name in
                 ("datasets", "fields", "figure_inputs", "equations", "reuse", "mpi_members",
                  "climate_assets", "climate_fields", "diagnostic_inputs")}
    essential.update({"archive/climate/redraw.csv", "archive/climate/inputs.csv"})
    require(essential <= names and "docs/equations.md" in names, "Incomplete catalogue")
    files = {}
    for name in sorted(names):
        files[name] = digest(name)
        if refresh:
            data = (ROOT / name).read_bytes()
            hash_type = "sha256" if len(index[name]) == 64 else "sha1"
            oid = hashlib.new(hash_type, f"blob {len(data)}\0".encode() + data).hexdigest()
            require(index[name] == oid, f"Stage the exact reviewed bytes first {name}")
        else:
            require(files[name] == expected[name], f"SHA-256 mismatch {name}")
    meta = {p: json.loads((ROOT / p).read_text(encoding="utf-8")) for p in files if p.endswith(".json")}
    docs = {p: (ROOT / p).read_text(encoding="utf-8") for p in files if p.endswith(".md")}
    links = check_links(docs, set(files) | {MANIFEST})
    numbered(files, meta)
    diagnostics(files, meta)
    historical_figures(files)
    climate_redraws(files, meta)
    selection(files, meta)
    print(f"Local links {links}, JSON files {len(meta)}, manifest entries {len(files)}")
    if refresh:
        payload = "".join(f"{h}  {p}\n" for p, h in files.items())
        tmp = ROOT / (MANIFEST + ".new")
        with tmp.open("x", encoding="utf-8", newline="\n") as fp:
            fp.write(payload)
        os.replace(tmp, ROOT / MANIFEST)
        print("Refreshed checksums.sha256 only. Review and stage it separately.")
    else:
        mode = "Git index coverage" if index is not None else "manifest only, no Git index"
        print(f"PASS | {mode} | metadata and file integrity only")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--refresh", action="store_true", help="Rewrite only the manifest after staging reviewed files")
    args = cli.parse_args()
    try:
        run(args.refresh)
    except (ValueError, OSError, csv.Error, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"FAIL | {exc}")
