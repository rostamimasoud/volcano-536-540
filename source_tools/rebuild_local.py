"""Read supplied records and rebuild selected figure inputs. No networking."""
import argparse
import csv
import hashlib
import io
import re
import json
import zipfile
from pathlib import Path
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent

def require(cond, label):
    if not cond:
        raise ValueError(label)

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def encode(rows, eol="\n"):
    f = io.StringIO(newline="")
    csv.writer(f, lineterminator=eol).writerows(rows)
    return f.getvalue().encode("utf-8")

def verify_digest(raw, expected):
    require(digest(raw) == expected, "Output differs from the archived reference. Inspect the source version, columns and units.")

def noaa(alps, altai):
    out = [["site","year","anomaly_degC","reported_lower_degC","reported_upper_degC",
            "uncertainty_type","season","calibration_as_recorded","dataset","repository",
            "doi","raw_source_label","event_year","dataset_doi"]]
    for site,raw,err in (("Alps",alps,"EXTERNAL_REFERENCE"),("Altai",altai,"OWN_SERIES_BOOTSTRAP")):
        lines = raw.decode("utf-8-sig",errors="replace").splitlines()
        starts = [idx for idx,line in enumerate(lines) if line.strip().startswith("age_AD\t")]
        require(len(starts)==1, "Expected one NOAA header")
        start=starts[0]
        hdr = [x.strip() for x in lines[start].split("\t")]
        names=("tempanom-JJA","tempanom-JJA-","tempanom-JJA+")
        require(all(hdr.count(k)==1 for k in names), "Missing or duplicated unsmoothed JJA field")
        fields=[hdr.index(k) for k in names]
        desc="\n".join(lines[:start]).lower()
        require("scaled 1900-2003" in desc and "half rmse" in desc and site.lower() in desc, "Check NOAA metadata")
        found={}
        for line in csv.reader(lines[start+1:],delimiter="\t"):
            if not line or not line[0].strip() or line[0].lstrip().startswith("#"):continue
            y=int(line[0].strip())
            if not (530<=y<=550):continue
            require(y not in found,"Duplicate year")
            x,lo,hi=[float(line[i]) for i in fields]
            require(lo<=x<=hi, "Unexpected bound ordering")
            found[y]=[site,y,x,lo,hi,"CENTER_MINUS_PLUS_HALF_RMSE_"+err,"June-August",
                      "scaled 1900-2003",site+"2016Temp","NOAA WDS Paleoclimatology / NCEI",
                      "10.1038/ngeo2652",site.lower()+"2016temp.txt",y in (536,540),"10.25921/w7sr-x735"]
        require(sorted(found)==list(range(530,551)), "Incomplete year window")
        out.extend(found[y] for y in sorted(found))
    return encode(out)

def pangaea(raw,t03):
    lines=raw.decode('utf-8-sig').splitlines()
    header=lines.index('*/')+1
    require('10.1594/PANGAEA.971968' in '\n'.join(lines[:header]),"Expected eVolv2k v4 reference")
    names=lines[header].split('\t')
    cols=[]
    for key in ('VSSI [Tg]','VSSI std dev'):
        col,=[j for j,c in enumerate(names) if c.startswith(key)]
        cols.append(col)
    cat={}
    for r in csv.reader(lines[header+1:],delimiter='\t'):
        if not r or r[0] not in ('536','540'):continue
        require(r[0] not in cat,"Ambiguous catalogue event")
        cat[r[0]]=tuple(float(r[j]) for j in cols)
    require(set(cat)=={'536','540'},'Incomplete catalogue')
    out=[['event','label','role','median_TgS','q16','q84','q02_5','q97_5']]
    b=list(csv.DictReader(io.StringIO(t03.decode('utf-8-sig'))))
    keys=('536_RAW_TF2','536_RAW_TF1','536_RAW_TF4','540_TF1','540_TF2')
    for key in keys:
        v,=[r for r in b if r['branch']==key]
        label=v['role']+' '+key.split('_')[-1]
        out.append([key[:3],label,'primary' if v['role'].endswith(' main') else 'alternative']+
                   [v['VSSI_corrected_'+n] for n in ('median','q16','q84','q02_5','q97_5')])
    for y in ('536','540'):
        mid,sd=cat[y]
        require(mid>0 and sd>0, "Nonpositive catalogue value")
        # Preserve the project's label. The v2 check is separate from this v4 import.
        out.append([y,y+' catalog v2/v4','catalog',mid,mid-sd,mid+sd,'',''])
    return encode(out,'\r\n')

def tables(docx):
    ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with zipfile.ZipFile(io.BytesIO(docx)) as z:
        require(z.getinfo('word/document.xml').file_size<8*1024*1024, "Unexpected XML size")
        tree=ET.fromstring(z.read('word/document.xml'))
    def value(cell):
        return ''.join(x.text or '' for x in cell.findall('.//w:t',ns)).strip()
    return [[[value(c) for c in r.findall('./w:tc',ns)] for r in table.findall('./w:tr',ns)]
            for table in tree.findall('.//w:tbl',ns)]

def cores(docx):
    ts=tables(docx)
    a=ts[0]
    require(a[0][:2]==['Ice core','Coordinates'] and a[1][2:4]==['536','540'] and 'kg/km2' in a[0][2], 'Unexpected Table S1')
    out=[['Event','Hemisphere','Core','Value','Uncertainty','Unit','Quantitative_Member','Evidence_Status','Display_Order']]
    coord=[]
    for idx,r in enumerate(a[2:],start=3):
        if not r[0] or 'sample mean' in r[0].lower():continue
        m=re.fullmatch(r'([\d.]+)°([NS]),\s*([\d.]+)°([EW])',r[1])
        require(bool(m),'Check core coordinates')
        lat=float(m[1])*(1 if m[2]=='N' else -1)
        lon=float(m[3])*(1 if m[4]=='E' else -1)
        coord.append((idx,r[0],lat,lon,r[-1]))
        for y,flux in zip(a[1][2:4],r[2:4]):
            if flux=='N/A':continue
            x=re.fullmatch(r'(\d+(?:\.\d+)?)\s*±\s*(\d+(?:\.\d+)?)', flux)
            require(bool(x),'Ambiguous flux in S1')
            out.append([y,'Greenland' if lat>0 else 'Antarctica',r[0],float(x[1]),float(x[2]),
                        'kg/km2','YES','VERIFIED_PRIMARY',len(coord)])
    require(len(coord)==8 and len(out)==14,'Unexpected coverage')
    return encode(out,'\r\n'),coord

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True,help='Unused directory')
    p.add_argument('--toohey',type=Path,help='Original electronic supplement in DOCX')
    p.add_argument('--catalogue',type=Path,help='PANGAEA.971968 tab-separated file')
    p.add_argument('--branches',type=Path,help='Project table T03')
    p.add_argument('--alps',type=Path)
    p.add_argument('--altai',type=Path)
    a=p.parse_args()
    require(bool(a.catalogue)==bool(a.branches),'Provide both the v4 catalogue and T03')
    require(bool(a.alps)==bool(a.altai),'Provide both NOAA records')
    require(any([a.toohey,a.catalogue,a.alps]),'Specify at least one source group')
    require(not a.output.exists(),"Use a new directory")
    results={}
    src={k:path.read_bytes() for k,path in vars(a).items() if path and k!='output'}
    spec=json.loads((HERE/'targets.json').read_text(encoding='utf8'))
    if a.toohey:results['T01']=cores(src['toohey'])[0]
    if a.catalogue:
        verify_digest(src['branches'],spec['T03']['sha256'])
        results['P02']=pangaea(src['catalogue'],src['branches'])
    if a.alps:results['P39']=noaa(src['alps'],src['altai'])
    for k,v in results.items():verify_digest(v,spec[k]['sha256'])
    a.output.mkdir(parents=True,exist_ok=False)
    for k,v in results.items():
        dest=a.output/spec[k]['file']
        with dest.open('xb') as f:f.write(v)
    audit={kind:{k:digest(v) for k,v in table.items()} for kind,table in [('input_sha256',src),('output_sha256',results)]}
    with (a.output/'import.json').open('x',encoding='utf8') as f:json.dump(audit,f,indent=2)
    print('Verified:',', '.join(results))
if __name__=='__main__':main()

