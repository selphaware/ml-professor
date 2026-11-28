"""Fetch the alternative.me Crypto Fear and Greed Index, as received.

Paths resolve from this file, so the script runs from any folder. It empties
and rewrites data/raw/fng/, and writes the "fng" entry of
data/raw/manifest.json, leaving every other entry as it was. The last day is
the Bitstamp entry's last completed day, already in the manifest (the last
day of tables A to D). It must be a day that has ended.

One request, with no key: the full history, https://api.alternative.me/fng/
with limit=0 and format=json. The API has no parameter that ends the history
at a date: its answer always runs to the latest value. The answer is saved
as received, byte for byte, and the manifest entry lists every value it
holds that is dated after the last day. Those values belong to no row of the
tables, and the build must not read them.

The answer is checked before anything is written: JSON, a data list, no
error in its metadata, and in every record a value that is a whole number
from 0 to 100, a classification, and a timestamp in whole seconds that is
not in the future.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE.parent / "data" / "raw"
OUT = RAW / "fng"
MANIFEST = RAW / "manifest.json"
SOURCE = "fng"
FILE_NAME = "fng_all.json"

URL = "https://api.alternative.me/fng/"
PARAMS = {"limit": "0", "format": "json"}
KEEP_HEADERS = ("Date", "Last-Modified", "ETag", "Cache-Control", "Age", "Expires",
                "Content-Type", "Content-Length", "CF-Cache-Status")
USER_AGENT = "crypto-dataset-fetch/1.0"


class FetchError(RuntimeError):
    """The source did not answer as expected."""


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso(moment: datetime) -> str:
    return moment.strftime("%Y-%m-%dT%H:%M:%SZ")


def http_get(url: str, params: dict):
    """GET with a few retries on rate limits and server errors.

    Returns the full URL, the UTC time of the request, the HTTP status, the
    headers kept for the manifest, and the body as received.
    """
    full = url + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(full, headers={"User-Agent": USER_AGENT,
                                                    "Accept": "application/json"})
    for attempt in range(1, 5):
        fetched = utc_now()
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                headers = {k: response.headers[k] for k in KEEP_HEADERS if k in response.headers}
                return full, fetched, response.status, headers, response.read()
        except urllib.error.HTTPError as exc:
            body = exc.read()[:400]
            if exc.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(5 * attempt)
                continue
            raise FetchError(f"{full} answered HTTP {exc.code}: {body!r}") from None
        except urllib.error.URLError as exc:
            if attempt < 4:
                time.sleep(5 * attempt)
                continue
            raise FetchError(f"{full} could not be reached: {exc.reason}") from None
    raise AssertionError("unreachable")


def check(body: bytes, url: str, fetched: datetime) -> list[dict]:
    """The records of the answer, after checking its shape."""
    try:
        doc = json.loads(body)
    except ValueError:
        raise FetchError(f"{url} did not return JSON: {body[:300]!r}") from None
    if not isinstance(doc, dict) or not isinstance(doc.get("data"), list) or not doc["data"]:
        raise FetchError(f"{url}: no data list: {body[:300]!r}")
    meta = doc.get("metadata")
    if isinstance(meta, dict) and meta.get("error"):
        raise FetchError(f"{url}: the metadata reports an error: {meta['error']!r}")
    now = int(fetched.timestamp())
    out = []
    for i, rec in enumerate(doc["data"]):
        if not isinstance(rec, dict):
            raise FetchError(f"{url}: record {i} is not an object: {rec!r}")
        value, label, stamp = rec.get("value"), rec.get("value_classification"), rec.get("timestamp")
        if not (isinstance(value, str) and value.isdigit() and 0 <= int(value) <= 100):
            raise FetchError(f"{url}: record {i} has the value {value!r}")
        if not (isinstance(label, str) and label.strip()):
            raise FetchError(f"{url}: record {i} has no classification: {rec!r}")
        if not (isinstance(stamp, str) and stamp.isdigit()):
            raise FetchError(f"{url}: record {i} has the timestamp {stamp!r}")
        if int(stamp) > now + 60:
            raise FetchError(f"{url}: record {i} is dated in the future: {rec!r}")
        out.append({"value": int(value), "label": label, "stamp": int(stamp)})
    return out


def write_manifest(entry: dict) -> None:
    """Set this source's entry in manifest.json; every other entry keeps its bytes."""
    before = MANIFEST.read_bytes()
    manifest = json.loads(before)
    if (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8") != before:
        raise FetchError("manifest.json does not re-serialise to its own bytes; not touched")
    others = {k: v for k, v in manifest.items() if k != SOURCE}
    manifest[SOURCE] = entry
    text = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    temporary = MANIFEST.with_name(MANIFEST.name + ".tmp")
    temporary.write_bytes(text.encode("utf-8"))
    os.replace(temporary, MANIFEST)
    after = json.loads(MANIFEST.read_bytes())
    if {k: v for k, v in after.items() if k != SOURCE} != others:
        raise FetchError("an entry of another source changed in manifest.json")


def main() -> int:
    started = utc_now()
    manifest = json.loads(MANIFEST.read_bytes())
    last_day = date.fromisoformat(manifest["bitstamp"]["last_complete_day"])
    if last_day >= started.date():
        raise FetchError(f"the last day {last_day} has not ended")
    print(f"last day: {last_day} (the Bitstamp entry's last completed day)")

    url, fetched, status, headers, body = http_get(URL, PARAMS)
    records = check(body, url, fetched)
    days = sorted({datetime.fromtimestamp(r["stamp"], timezone.utc).date() for r in records})
    later = sorted((r for r in records
                    if datetime.fromtimestamp(r["stamp"], timezone.utc).date() > last_day),
                   key=lambda r: r["stamp"])
    newest = json.loads(body)["data"][0]

    OUT.mkdir(parents=True, exist_ok=True)
    for old in OUT.iterdir():
        if old.is_file():
            old.unlink()
    (OUT / FILE_NAME).write_bytes(body)
    entry = {
        "script": "scripts/fetch_fng.py",
        "run_started_utc": iso(started),
        "last_complete_day": last_day.isoformat(),
        "storage": "one JSON file, the response body byte for byte; the API cannot end "
                   "its history at a date, so values dated after last_complete_day are "
                   "listed in days_after_last_day and are not read by the build",
        "files": [{
            "file": f"fng/{FILE_NAME}",
            "url": url,
            "fetched_utc": iso(fetched),
            "http_status": status,
            "bytes": len(body),
            "rows": len(records),
            "sha256": hashlib.sha256(body).hexdigest(),
            "first": days[0].isoformat(),
            "last": days[-1].isoformat(),
            "days_after_last_day": [
                {"date": datetime.fromtimestamp(r["stamp"], timezone.utc).date().isoformat(),
                 "timestamp": r["stamp"], "value": r["value"]} for r in later],
            "newest_record": newest,
            "response_headers": headers,
        }],
    }
    write_manifest(entry)
    print(f"{FILE_NAME}: {len(records)} records, {len(days)} dates {days[0]}..{days[-1]}, "
          f"{len(body)} bytes, HTTP {status}; fetched {iso(fetched)}")
    print(f"newest record: {json.dumps(newest)}")
    print(f"headers: {json.dumps(headers)}")
    print(f"dated after {last_day}: {len(later)} "
          + ", ".join(f"{e['date']} ({e['value']})" for e in entry["files"][0]["days_after_last_day"]))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except FetchError as exc:
        print(f"FETCH FAILED: {exc}", file=sys.stderr)
        sys.exit(1)