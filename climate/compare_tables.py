"""Cross-check the earlier three tables without importing their generating scripts."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from vertical import column, interval_reference, lookup, normalize, project, require


class ArchivedTables:
    def __init__(self, root):
        registry = Path(__file__).with_name("reference") / "evidence_sha256.json"
        manifest = json.loads(registry.read_text())
        self.tables = {}
        for name, digest in manifest.items():
            if not name.endswith(".csv"):
                continue
            path = root / name
            require(hashlib.sha256(path.read_bytes()).hexdigest() == digest, "different " + name)
            with path.open(encoding="utf-8-sig", newline="") as f:
                self.tables[name] = list(csv.DictReader(f))
        self.counts = {"L47": 0, "July_layer_tau": 0, "band_month": 0}

    def compare(self, fields, event, year, kind):
        case = f"{event}_H30"
        aod, ext = fields["aod"], fields["ext"]
        subset = [r for r in self.tables["column_survival_by_band_month.csv"]
                  if r["case"] == case and int(r["year"]) == year and r["kind"] == kind]
        require(len(subset) == aod.shape[0] * 12, "band/month rows")
        # Replicate the old table's diagnostic weights only. No T63 climate means here.
        weights = np.cos(np.deg2rad(fields["lat"]))
        mid, dz = column(101325)
        idx = lookup(mid, fields["p_lim"])
        profile = project(ext.swapaxes(0, 1), idx)
        tau, lost = normalize(profile, dz, aod)
        expected = [np.average(x, axis=1, weights=weights)
                    for x in (aod, tau.sum(axis=0), tau[33:].sum(axis=0))]
        seen = set()
        for r in subset:
            i, m = int(r["band"])-1, int(r["month"])-1
            require(0 <= i < aod.shape[0] and 0 <= m < 12 and (i, m) not in seen, "band key")
            seen.add((i, m))
            reported = [float(r[k]) for k in ("global_aod_in_file", "global_aod_reaching_model",
                        "global_aod_placed_in_levels_34_47_only")]
            require(np.allclose([v[i, m] for v in expected], reported, rtol=1e-11, atol=1e-14)
                    and int(r["rows_with_aod"]) == np.count_nonzero(aod[i, :, m])
                    and int(r["rows_with_aod_but_zero_profile"]) == lost[i, :, m].sum(), "column QA")
            self.counts["band_month"] += 1
        if year != event or kind != "sw":
            return
        edges = fields["p_lim"]
        lat = int(aod[:, :, 6].mean(axis=0).argmax())
        for ps in (101325, 70000):
            mid, dz = column(ps)
            raw, direct = lookup(mid, edges), interval_reference(mid, edges)
            key = [r for r in self.tables["pressure_index_mapping_L47.csv"]
                   if r["case"] == case and float(r["surface_pressure_Pa"]) == ps]
            require([int(r["model_level_top_to_bottom"]) for r in key] == list(range(1,48)), "level key")
            for i, r in enumerate(key):
                require(int(r["forcing_layer_assigned_by_reader"]) == raw[i]+1
                        and int(r["forcing_layer_containing_p_mid_0_if_none"]) == direct[i]+1
                        and abs(mid[i]-float(r["p_mid_Pa"])) <= .005001
                        and abs(edges[raw[i]]-float(r["assigned_layer_bound1_Pa"])) <= .005001
                        and abs(edges[raw[i]+1]-float(r["assigned_layer_bound2_Pa"])) <= .005001,
                        "index mismatch")
                self.counts["L47"] += 1
            for band in (1, 10):
                key = [r for r in self.tables["extinction_placement_replay.csv"]
                       if r["case"] == case and float(r["surface_pressure_Pa"]) == ps
                       and int(r["band"]) == band and int(r["month"]) == 7 and int(r["lat_row"]) == lat+1]
                require([int(r["model_level"]) for r in key] == list(range(1,48)), "July keys")
                for index, field, tag in [(raw, "tau_layer_as_run", "layer_reader"),
                                          (direct, "tau_layer_if_correct", "layer_correct")]:
                    v = ext[band-1, :, lat, 6]
                    optical, _ = normalize(project(v, index), dz, np.asarray(aod[band-1,lat,6]))
                    require(np.array_equal(index+1, [int(r[tag]) for r in key])
                            and np.allclose(optical, [float(r[field]) for r in key],
                                            rtol=1e-11, atol=1e-14), "profile mismatch")
                self.counts["July_layer_tau"] += len(key)

    def finish(self):
        require(self.counts == {"L47": 188, "July_layer_tau": 376, "band_month": 2160},
                "incomplete comparison")
        return self.counts
