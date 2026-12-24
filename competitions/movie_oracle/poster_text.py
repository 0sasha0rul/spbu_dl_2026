"""Read the supplied poster JPEGs locally with macOS Vision. No catalogue lookup."""
import base64
import csv
from pathlib import Path
import subprocess
import zipfile

from common import ARCHIVE, CACHE, ROOT, read_data


def main():
    rows, _, _, _, posters = read_data()
    temp = ROOT / "inputs" / "derived" / "movie-genre"
    temp.mkdir(parents=True, exist_ok=True)
    binary = temp / "poster_ocr"
    subprocess.run(["swiftc", "-O", "-module-cache-path", str(temp / "swift-cache"),
                    str(ROOT / "poster_ocr.swift"), "-o", str(binary)], check=True)
    dest = CACHE / "poster_text.csv"
    if dest.exists():
        raise FileExistsError(dest)
    CACHE.mkdir(exist_ok=True)
    tmp = temp / "poster_text.csv"
    with zipfile.ZipFile(ARCHIVE) as z, tmp.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["Id", "OCR"])
        with subprocess.Popen([str(binary)], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
            count = 0
            for i, (row, name) in enumerate(zip(rows, posters), start=1):
                proc.stdin.write(row["Id"].encode() + b"\t" + base64.b64encode(z.read(name)) + b"\n")
                proc.stdin.flush()
                line = proc.stdout.readline().decode().rstrip("\n")
                movie, text = line.split("\t", 1)
                assert movie == row["Id"]
                count += int(bool(text))
                writer.writerow([movie, text])
                if i % 500 == 0 or i in (10, len(rows)):
                    out.flush()
                    print("OCR", i, "readable", count, flush=True)
            proc.stdin.close()
            assert proc.wait() == 0
    tmp.replace(dest)


if __name__ == "__main__":
    main()
