"""Download UCI Wine Quality (id 186), record sha256. Licence: CC BY 4.0."""
import hashlib, io, urllib.request, zipfile, pathlib

URL = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
out = pathlib.Path("data/raw")
out.mkdir(parents=True, exist_ok=True)
blob = urllib.request.urlopen(URL, timeout=60).read()
lines = [f"zip {URL} sha256={hashlib.sha256(blob).hexdigest()}"]
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    for n in z.namelist():
        d = z.read(n)
        if n.endswith(("winequality-red.csv", "winequality.names")):
            (out / pathlib.Path(n).name).write_bytes(d)
        lines.append(f"{n} sha256={hashlib.sha256(d).hexdigest()}")
pathlib.Path("data/SOURCES.txt").write_text("\n".join(lines) + "\nLicence: CC BY 4.0 (UCI dataset page)\n")
print("\n".join(lines))
