import os
import urllib.request
import tarfile

URLS = {
    "train": "https://raw.githubusercontent.com/stefan-it/nmt-en-vi/master/data/train-en-vi.tgz",
    "dev": "https://raw.githubusercontent.com/stefan-it/nmt-en-vi/master/data/dev-2012-en-vi.tgz",
    "test": "https://raw.githubusercontent.com/stefan-it/nmt-en-vi/master/data/test-2013-en-vi.tgz"
}

def download_and_extract():
    target_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "iwslt15")
    os.makedirs(target_dir, exist_ok=True)

    print(f"Downloading IWSLT'15 En-Vi dataset to {target_dir}")

    opener = urllib.request.build_opener()
    opener.addheaders = [('User-Agent', 'Mozilla/5.0')]
    urllib.request.install_opener(opener)

    for name, url in URLS.items():
        tgz_path = os.path.join(target_dir, f"{name}.tgz")
        print(f"Downloading {name} from {url}...")
        urllib.request.urlretrieve(url, tgz_path)
        size_mb = os.path.getsize(tgz_path) / (1024 * 1024)
        print(f"  saved {size_mb:.2f} MB, extracting...")

        with tarfile.open(tgz_path, "r:gz") as tar:
            tar.extractall(path=target_dir)
            for m in tar.getmembers():
                print(f"  extracted {m.name} ({m.size:,} bytes)")
        os.remove(tgz_path)

    print("\nDataset files:")
    for f in os.listdir(target_dir):
        fp = os.path.join(target_dir, f)
        if os.path.isfile(fp):
            with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                line_count = 0
                for _ in fh:
                    line_count += 1
            print(f"  {f:20s}: {line_count:,} lines ({os.path.getsize(fp)/(1024*1024):.2f} MB)")

if __name__ == "__main__":
    download_and_extract()
