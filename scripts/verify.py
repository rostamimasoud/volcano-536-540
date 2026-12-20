"""Read-only file and relational checks. No climate or aerosol model required."""
from pathlib import Path
import csv,json,hashlib,math
root=Path(__file__).resolve().parents[1]
def rows(name):
    with (root/name).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def require(v,label):
    if not v:raise ValueError(label)
def digest(name):
    p=(root/name).resolve()
    require(p.is_relative_to(root),name)
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for line in (root/'checksums.sha256').read_text().splitlines():
    h,name=line.split('  ',1)
    require(digest(name)==h,name)
data={v['id']:v for v in rows('catalog/datasets.csv')}
fig=json.loads((root/'catalog/figures.json').read_text(encoding='utf-8'))
refs=rows('catalog/figure_inputs.csv')
require(len(fig)==11 and len(data)==46 and len(refs)==43,'catalogue extent')
for k,a in data.items():
    require(digest(a['repository_file'])==a['sha256'],k)
    r=rows(a['repository_file'])
    require(len(r)==int(a['rows']) and all(None not in v and None not in v.values() and len(v)==int(a['columns']) for v in r),k)
for k,meta in fig.items():
    path='figures/Fig'+k+'/'
    rel=rows(path+'inputs.csv')
    require(rel==[v for v in refs if v['figure']==k],k)
    require([v['id'] for v in rel]==meta['inputs'],k)
    for v in rel:
        a=data[v['id']]
        require(a['sha256']==v['sha256'] and a['repository_file']==v['repository_file'],k)
    for ext in ['png','pdf']:require(digest(path+'figure.'+ext)==meta[ext+'_sha256'],k)
def t(key):return rows(data[key]['repository_file'])
core=t('T01')
require([sum(r['Event']==e and r['Hemisphere']==h for r in core) for e in ('536','540') for h in ('Greenland','Antarctica')]==[4,1,4,4],'core coverage')
for e in ('536','540'):
    group=[v for v in t('T05') if v['event']==e]
    require(len(group)==250 and math.isclose(sum(float(v['weight_corrected']) for v in group),1,abs_tol=1e-7),'weight sum')
sc={v['scenario_id']:v['event'] for v in t('T07')}
weights={(r['event'],r['draw_index']) for r in t('T05')}
pairs={(r['scenario_id'],r['draw_index']) for r in t('T08')}
require(len(sc)==10 and len(pairs)==2500 and all((sc[k],m) in weights for k,m in pairs),'draw joins')
for r in t('T11'):
    require(r['scenario_536'].split('_')[-1]==r['reference_540'].split('_')[-1],'month matching')
print('Verified checksums, 46 datasets, 43 figure input links, 11 PNG/PDF pairs and selected scientific keys.')

# Check the displayed constraints without importing the production code.
import ast
tree = ast.parse((root/"analysis/stage2_inversion/posterior_quadrature.py").read_text(encoding="utf8"))
lit = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
       and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("CORES", "WAIS_536_CORRECTED")}
compiled = {(str(e), "Antarctica" if h=="Antarctic" else h, code): (value, sd)
            for e, hemis in lit["CORES"].items() for h, z in hemis.items() for code,value,sd in z}
catalogue = {(r["Event"], r["Hemisphere"], r["Core"].replace(" ","")):
             (float(r["Value"]),float(r["Uncertainty"])) for r in core}
require(len(compiled)==13 and compiled==catalogue, "T01 versus quadrature constants")
require(lit["WAIS_536_CORRECTED"]==(6.2,2.8) and t("T02")[0]["Status"].startswith("UNRESOLVED"), "WAIS record")
registry=t("P18")
for e in ("536","540"):
    expected={r["Core"].replace(" ","") for r in core if r["Event"]==e}
    observed={r["site"].replace("WAIS Divide","WAIS").replace(" ","") for r in registry if r["event_"+e]!="N/A"}
    require(observed==expected,"P18 versus T01 sites "+e)
require([r["Core_Count"].split()[0] for r in t("P41")]==["4","1","13","4","14"],"Flux, annual coverage and composite")
q=t("P19")
require(len(q)==3 and all(d["Evidence_Status"]!="LOCAL_DIAGNOSTIC" for d in q),"P19 scope")
for site,value in (("Tunu2013",.59),("NEEM-2011-S1",.50)):
    r,=[r for r in q if site in r["Quantity"]]
    require(r["Event"]=="536" and r["MainFigure_Eligible"]=="YES" and float(r["Value"])==value and float(r["Uncertainty"])==.08,site)
r,=[r for r in q if r["Event"]=="540"]
require(r["MainFigure_Eligible"]=="NO" and not r["Uncertainty"] and "qualitative" in r["Value"],"540 qualitative")
proxy=t("P39")
require(len(proxy)==42 and {(r["site"],int(r["year"])) for r in proxy}=={(s,y) for s in ("Alps","Altai") for y in range(530,551)},"P39 span")
require(all(r['dataset_doi']=="10.25921/w7sr-x735" and r["doi"]=="10.1038/ngeo2652" for r in proxy),"Separate DOIs")
from statistics import median
for group in t("P38"):
    members=[v for v in t("P37") if v['region']==group['region']]
    delta=[float(v['anomaly_540_degC'])-float(v['anomaly_536_degC']) for v in members]
    require(len({r["member"] for r in members})==len(members)==int(group['n_members'])==10,'Unique paired members')
    require(all(math.isclose(x,float(v['paired_anomaly_540_minus_536_degC']),abs_tol=1e-12) for v,x in zip(members,delta)),'Difference sign')
    require(math.isclose(median(delta),float(group['paired_540_minus_536_median_degC']),abs_tol=1e-12),'Within-member median')
print("Passed cross-checks for ice-core observations, isotope attribution, sample types, NOAA identifiers and paired summaries.")


def verify_climate_record():
    """Check the included record offline. Regeneration requires external research inputs."""
    folder = root / "climate" / "reference"
    report = json.loads((folder / "replay.json").read_text(encoding="utf-8"))
    require(report["production_ready"] is False and report["status"] == "ARCHIVED_PLACEMENT_FAILED",
            "climate evidence boundary")
    require(report["historical_rows_checked"] == {"L47": 188, "July_layer_tau": 376, "band_month": 2160},
            "historical comparisons")
    require([c["event"] for c in report["cases"]] == [536, 540], "two events")
    draws = {(r["scenario_id"], int(r["draw_index"])): float(r["VSSI_TgS"]) for r in t("T08")}
    for case in report["cases"]:
        scenario, number = case["draw"].rsplit("_D", 1)
        require(scenario.startswith(str(case["event"]) + "_") and int(number) == 125
                and draws[scenario, int(number)] == case["injected_TgS"], "climate mass vs T08")
    expected = {(e, y, k, p) for e in (536, 540) for y in (e-1, e, e+1)
                for k in ("sw", "ir") for p in (101325, 70000, 45000)}
    for sample in report["tests"]:
        e, y, k, p = (sample[q] for q in ("event", "year", "spectral", "pressure_Pa"))
        expected.remove((e, y, k, p))
        count = (14 if k == "sw" else 16) * 96 * 12 if y >= e else 0
        require(sample["positive"] == count and sample["first_L47_on_bin40"] ==
                {101325: 34, 70000: 38, 45000: None}[p], "pressure replay")
        require(sample["archive"]["lost"] == (count if p == 45000 else 0)
                and sample["archive"]["surviving_columns_with_any_tau_above_250hPa"] == 0
                and sample["reverse_only"]["nonzero_above_source_top"] == count
                and sample["cap40"]["nonzero_above_source_top"] == sample["cap40"]["lost"] == 0,
                "archived and diagnostic layouts")
    require(not expected and len(report["july"]) == 16, "monthly replay coverage")
    print("Checked climate audit record and draw masses. Production remains unverified.")


verify_climate_record()

# A standard-library cross-check of the B3 tables and B2 baselines.
import subprocess
import sys
subprocess.run([sys.executable, "-I", "-B", str(root / "climate/b3_tables.py")], check=True)
subprocess.run([sys.executable, "-I", "-B", str(root / "climate/verify_b4.py")], check=True)
