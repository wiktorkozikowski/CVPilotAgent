"""Download a random sample of real job offers from a job board's public sitemap.

Usage: python -m agent_project.fetch_offers justjoin|rocketjobs [count]

This is how data/offers_sample_*.json were made (see data/offers_data_source.md).
Reading the pages uses the same code as the hourly update (offer_server.scrape):
only the sitemap and single offer pages, never /api/, one request at a time.
"""

import json
import random
import sys
import time
import urllib.error
from pathlib import Path

from offer_server.scrape import SITES, fetch, offer_urls, parse_offer

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
DELAY_SECONDS = 1.0
SEED = 42


def main() -> None:
    site = sys.argv[1] if len(sys.argv) > 1 else ""
    if site not in SITES:
        raise SystemExit(f"Usage: fetch_offers {'|'.join(SITES)} [count]")
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 300

    urls = offer_urls(SITES[site])
    sample = random.Random(SEED).sample(urls, min(count, len(urls)))
    print(f"{site}: {len(urls)} offers in sitemap, fetching {len(sample)}", flush=True)

    # Resume: keep offers already saved for this sample.
    out_path = DATA_DIR / f"offers_sample_{site}.json"
    offers: list[dict] = []
    if out_path.exists():
        wanted = set(sample)
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        offers = [offer for offer in saved if offer["url"] in wanted]
        print(f"  resuming: {len(offers)} already saved", flush=True)
    done = {offer["url"] for offer in offers}

    for number, url in enumerate(sample, 1):
        if url in done:
            continue
        try:
            offer = parse_offer(url, fetch(url), site)
        except (urllib.error.URLError, TimeoutError) as error:
            print(f"  skip {url}: {error}", flush=True)
            offer = None
        if offer:
            offers.append(offer)
        if number % 25 == 0 or number == len(sample):
            out_path.write_text(
                json.dumps(offers, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            print(f"  {number}/{len(sample)} fetched, {len(offers)} saved", flush=True)
        time.sleep(DELAY_SECONDS)
    print(f"Saved {len(offers)} offers to {out_path}")


if __name__ == "__main__":
    main()
