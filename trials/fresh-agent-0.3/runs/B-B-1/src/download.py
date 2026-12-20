import hashlib, sys, zipfile, io, urllib.request, json, pathlib
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
raw = urllib.request.urlopen(URL, timeout=60).read()
rec = {"url": URL, "licence": "CC BY 4.0 (UCI dataset 275 page)",
       "zip_sha256": hashlib.sha256(raw).hexdigest(), "files": {}}
z = zipfile.ZipFile(io.BytesIO(raw))
for n in z.namelist():
    b = z.read(n)
    if "/" in n or ".." in n:
        continue
    (out / n).write_bytes(b)
    rec["files"][n] = hashlib.sha256(b).hexdigest()
pathlib.Path("results").mkdir(exist_ok=True)
json.dump(rec, open("results/data_provenance.json", "w"), indent=1)
print(rec)
