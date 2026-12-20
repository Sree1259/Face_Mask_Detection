"""Download the masked / unmasked face dataset (~1,376 images).

Source: https://github.com/prajnasb/observations (experiements/data)
Result:
    dataset/with_mask/*.jpg
    dataset/without_mask/*.jpg
"""
import io
import os
import shutil
import urllib.request
import zipfile

ZIP_URL = "https://codeload.github.com/prajnasb/observations/zip/refs/heads/master"
PREFIX = "observations-master/experiements/data/"

def main(out_dir: str = "dataset") -> None:
    if all(os.path.isdir(os.path.join(out_dir, c)) and os.listdir(os.path.join(out_dir, c))
           for c in ("with_mask", "without_mask")):
        print("[skip] dataset already present")
        return
    print("[download] dataset zip from GitHub (this can take a minute)...")
    data = urllib.request.urlopen(ZIP_URL).read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for member in zf.namelist():
            if not member.startswith(PREFIX) or member.endswith("/"):
                continue
            rel = member[len(PREFIX):]
            cls = rel.split("/")[0]
            if cls not in ("with_mask", "without_mask"):
                continue
            target = os.path.join(out_dir, rel)
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with zf.open(member) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
    for c in ("with_mask", "without_mask"):
        print(f"  {c}: {len(os.listdir(os.path.join(out_dir, c)))} images")
    print("[done]")

if __name__ == "__main__":
    main()
