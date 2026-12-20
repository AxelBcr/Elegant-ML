"""Download UCI Bike Sharing (id 275) into the dir given as argv[1]; record sha256 in results/."""
import hashlib, io, sys, urllib.request, zipfile, pathlib
out = pathlib.Path(sys.argv[1]); out.mkdir(exist_ok=True)
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
raw = urllib.request.urlopen(URL).read()
lines = [f"url {URL}", f"zip sha256 {hashlib.sha256(raw).hexdigest()}"]
z = zipfile.ZipFile(io.BytesIO(raw))
for n in z.namelist():
    b = z.read(n)
    if n in ("hour.csv", "Readme.txt"):
        (out / n).write_bytes(b)
        lines.append(f"{n} sha256 {hashlib.sha256(b).hexdigest()}")
pathlib.Path("results").mkdir(exist_ok=True)
pathlib.Path("results/data_provenance.txt").write_text(
    "\n".join(lines) + "\nlicence CC BY 4.0 (UCI dataset page, doi 10.24432/C5W894)\n")
print("\n".join(lines))
