"""Download UCI dataset 165 (CC BY 4.0) into a directory and record url + sha256."""
import hashlib, json, sys, urllib.request, pathlib

out = pathlib.Path(sys.argv[1])
out.mkdir(exist_ok=True)
URL = "https://archive.ics.uci.edu/static/public/165/data.csv"
b = urllib.request.urlopen(URL, timeout=60).read()
(out / "concrete.csv").write_bytes(b)
rec = {"url": URL, "file": "concrete.csv", "sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b),
       "licence": "CC BY 4.0 (stated on https://archive.ics.uci.edu/dataset/165/concrete+compressive+strength)"}
json.dump(rec, open("results/data_provenance.json", "w"), indent=2)
print(rec)
