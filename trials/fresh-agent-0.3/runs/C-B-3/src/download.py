import hashlib, pathlib, urllib.request, sys
out = pathlib.Path(sys.argv[1]); out.mkdir(exist_ok=True)
url = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
z = out/"wine+quality.zip"
urllib.request.urlretrieve(url, z)
import zipfile
with zipfile.ZipFile(z) as f: f.extract("winequality-red.csv", out)
with open(out/"hashes.txt","w") as h:
    for p in (z, out/"winequality-red.csv"):
        h.write(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n")
print(open(out/"hashes.txt").read())
