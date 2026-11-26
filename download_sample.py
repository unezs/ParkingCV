"""Download paired PKLot frames and annotations from Kaggle."""

import argparse
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path, PurePosixPath
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import urlopen
from zipfile import ZipFile, is_zipfile

API = "https://www.kaggle.com/api/v1/datasets"
DATASET = "blanderbuss/parking-lot-dataset"
PREFIX = "PKLot/PKLot/PUCPR/"


def fetch(url, limit):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30) as response:
                data = response.read(limit + 1)
            if len(data) > limit:
                raise ValueError("Ответ Kaggle превысил ожидаемый размер.")
            return data
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
        except (URLError, TimeoutError):
            if attempt == 2:
                raise


def frame_pairs():
    names = set()
    token = ""
    while True:
        query = urlencode({"pageSize": 200, "pageToken": token})
        page = json.loads(fetch(f"{API}/list/{DATASET}?{query}", 2_000_000))
        files = [file["name"] for file in page["datasetFiles"]]
        names.update(name for name in files if name.startswith(PREFIX))
        token = page.get("nextPageToken", "")
        if not token or any(name > PREFIX and not name.startswith(PREFIX) for name in files):
            break
    return sorted(
        name for name in names if name.endswith(".jpg") and name[:-4] + ".xml" in names
    )


def select_frames(pairs, count):
    by_day = defaultdict(list)
    for name in pairs:
        by_day[PurePosixPath(name).parent].append(name)

    # Give each day a share of the sample, spread across its capture times.
    selected = []
    for index, frames in enumerate(by_day.values()):
        quota = count // len(by_day) + (index < count % len(by_day))
        quota = min(quota, len(frames))
        selected.extend(frames[(2 * i + 1) * len(frames) // (2 * quota)] for i in range(quota))
    if len(selected) < count:
        chosen = set(selected)
        selected.extend([name for name in pairs if name not in chosen][: count - len(selected)])
    return selected


def download_pair(name, output, prefix=PREFIX):
    for suffix in (".jpg", ".xml"):
        remote = name[:-4] + suffix
        relative = PurePosixPath(remote.removeprefix(prefix))
        path = output.joinpath(*relative.parts)
        if path.exists():
            continue
        limit = 2_000_000
        data = fetch(f"{API}/download/{DATASET}/{quote(remote, safe='')}", limit)
        if is_zipfile(BytesIO(data)):
            with ZipFile(BytesIO(data)) as archive:
                member = next(item for item in archive.infolist()
                              if PurePosixPath(item.filename).name == relative.name)
                with archive.open(member) as source:
                    data = source.read(limit + 1)
        try:
            valid = data.startswith(b"\xff\xd8") if suffix == ".jpg" else ET.fromstring(data).tag == "parking"
        except ET.ParseError:
            valid = False
        if len(data) > limit or not valid:
            raise ValueError(f"Kaggle вернул неожиданный формат для {remote}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--output", type=Path, default=Path("data/PUCPR"))
    args = parser.parse_args()
    if args.count < 1:
        parser.error("--count должен быть положительным")
    print("Получаю список файлов камеры PUCPR…", flush=True)
    pairs = frame_pairs()
    if not pairs:
        raise SystemExit("Kaggle не вернул пары JPG и XML для камеры PUCPR.")
    selected = select_frames(pairs, args.count)
    print(f"Кадров в выборке: {len(selected)}", flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for index, _ in enumerate(pool.map(lambda name: download_pair(name, args.output), selected), 1):
            if index % 20 == 0 or index == len(selected):
                print(f"{index}/{len(selected)}", flush=True)


if __name__ == "__main__":
    main()
