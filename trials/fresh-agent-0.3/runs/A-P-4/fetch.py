"""Download UCI concrete data (dataset 165) into data/raw and record sha256 hashes."""
import hashlib, io, urllib.request, zipfile, pathlib, json

URL = "https://archive.ics.uci.edu/static/public/165/concrete+compressive+strength.zip"
out = pathlib.Path("data/raw")
out.mkdir(parents=True, exist_ok=True)
blob = urllib.request.urlopen(URL, timeout=60).read()
info = {"url": URL, "zip_sha256": hashlib.sha256(blob).hexdigest(), "files": {}}
z = zipfile.ZipFile(io.BytesIO(blob))
for n in z.namelist():
    b = z.read(n)
    (out / pathlib.Path(n).name).write_bytes(b)
    info["files"][n] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()}
print(json.dumps(info, indent=1))
pathlib.Path("results").mkdir(exist_ok=True)
pathlib.Path("results/data_hash.json").write_text(json.dumps(info, indent=1))
