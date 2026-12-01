#!/usr/bin/env python
"""CUA-Suite / VideoCUA: fetch only action logs + video metadata for every task.

Uses HTTP range requests against the per-application zips on Hugging Face
(ServiceNow/VideoCUA, MIT licence) so that videos are NOT downloaded here.
Output: data/raw/cuasuite/logs/<app>/<task_id>/{action_log.json,video_metadata.json}
and data/raw/cuasuite/index.json (dataset revision + per-zip member offsets).
Raw data stay local (not redistributed).
"""
import io, json, os, sys, zipfile, urllib.parse, time
from concurrent.futures import ThreadPoolExecutor
import requests

REPO = "ServiceNow/VideoCUA"
REV = "6ecc530df848f916bf0d195c66823ef8363abb93"  # dataset commit used (2026-03-30)
ROOT = "data/raw/cuasuite"


class HTTPFile(io.RawIOBase):
    """Minimal seekable read-only file over HTTP range requests."""

    def __init__(self, url, session):
        self.s = session
        r = self.s.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        self.url = r.url
        self.size = int(r.headers["content-length"])
        self.pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        if n == 0 or self.pos >= self.size:
            return b""
        end = min(self.size, self.pos + n) - 1
        for attempt in range(5):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=120)
                if r.status_code == 206:
                    break
            except requests.RequestException:
                pass
            time.sleep(2 * (attempt + 1))
        else:
            raise IOError("range request failed")
        self.pos += len(r.content)
        return r.content

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


def zip_url(app):
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/raw_data/{urllib.parse.quote(app)}.zip"


def list_apps():
    r = requests.get(f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/raw_data", timeout=60)
    r.raise_for_status()
    return sorted(x["path"].split("/")[-1][:-4] for x in r.json() if x["path"].endswith(".zip"))


def do_app(app):
    s = requests.Session()
    f = HTTPFile(zip_url(app), s)
    z = zipfile.ZipFile(io.BufferedReader(f, buffer_size=1 << 16))
    members = {}
    for zi in z.infolist():
        name = zi.filename
        members[name] = dict(offset=zi.header_offset, csize=zi.compress_size, size=zi.file_size)
        if name.endswith("action_log.json") or name.endswith("video_metadata.json"):
            out = os.path.join(ROOT, "logs", app, name)
            if os.path.exists(out):
                continue
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "wb") as g:
                g.write(z.read(name))
    return app, dict(zip_size=f.size, members=members)


def main():
    apps = list_apps()
    print(len(apps), "apps", flush=True)
    index = dict(repo=REPO, revision=REV, apps={})
    with ThreadPoolExecutor(12) as ex:
        for app, info in ex.map(do_app, apps):
            index["apps"][app] = info
            print(app, len(info["members"]), flush=True)
    json.dump(index, open(os.path.join(ROOT, "index.json"), "w"))


if __name__ == "__main__":
    main()
