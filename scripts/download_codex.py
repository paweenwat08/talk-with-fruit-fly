
import argparse
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

DATASET = "fafb"
SNAPSHOT = "783"

PRODUCTS = {
    "cell_types": "consolidated_cell_types",
    "connections": "connections_princeton",
}


def download(product_key: str) -> None:
    token = os.environ.get("CODEX_API_TOKEN")
    if not token:
        raise SystemExit(
            "Set CODEX_API_TOKEN in your environment first."
        )

    product = PRODUCTS[product_key]
    query = urlencode({
        "data_product": product,
        "dataset": DATASET,
        "api_token": token,
    })
    url = (
        "https://codex.flywire.ai/api/download_resource?"
        + query
    )

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    request = Request(
        url,
        headers={"User-Agent": "FruitFlyBrainResearch/0.1"},
    )

    print(f"Dataset: {DATASET}")
    print(f"Expected snapshot: {SNAPSHOT}")
    print(f"Product: {product}")
    print("Downloading from official Codex endpoint...")

    try:
        with urlopen(request, timeout=60) as response:
            first = response.read(2)

            # Gzip files begin with these two bytes.
            is_gzip = first == b"\x1f\x8b"
            suffix = ".csv.gz" if is_gzip else ".csv"
            output = RAW_DIR / f"{product}{suffix}"

            total = len(first)
            with output.open("wb") as file:
                file.write(first)

                while chunk := response.read(1024 * 1024):
                    file.write(chunk)
                    total += len(chunk)

    except Exception as exc:
        raise SystemExit(
            f"Download failed: {type(exc).__name__}: {exc}"
        ) from exc

    # Detect common error responses saved as files.
    with output.open("rb") as file:
        prefix = file.read(512).lstrip().lower()

    if prefix.startswith((b"<!doctype html", b"<html")):
        output.unlink(missing_ok=True)
        raise SystemExit(
            "The server returned HTML instead of a data file. "
            "Check your token and the official download portal."
        )

    print(f"Saved: {output.relative_to(ROOT)}")
    print(f"Size: {total:,} bytes")
    print(f"Gzip compressed: {is_gzip}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "product",
        choices=PRODUCTS.keys(),
        help="Which official data product to download",
    )
    args = parser.parse_args()
    download(args.product)
