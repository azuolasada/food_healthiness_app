import pandas as pd
import requests
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tqdm.auto import tqdm

OUT_DIR = Path("images")

def download_image(name: int, url: str):
    try:
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        file_path = OUT_DIR / f"{name}.jpg"

        with open(file_path, "wb") as f:
            f.write(response.content)
    except Exception as e:
        print(f"{name}: {e}")

def run_scraper():
    url_df = pd.read_csv("image_urls.csv")
    files = [int(f.stem) for f in OUT_DIR.iterdir() if f.is_file()]

    # Download only missing images
    missing_df = url_df[~url_df.index.isin(files)].copy()

    with tqdm(total=len(missing_df), desc="Downloading images", unit="img") as pbar:
        with ThreadPoolExecutor(max_workers=40) as executor:
            for row in missing_df.itertuples(index=True):
                fut = executor.submit(download_image, row.Index, row.image_url)
                fut.add_done_callback(lambda _f, p=pbar: p.update(1))

run_scraper()