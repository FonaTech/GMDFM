"""Small, public research sources. No code from downloaded files is executed."""

from __future__ import annotations

import hashlib

SOURCES = {
    "vote.csv": (
        "Voteview Congressional Roll-Call Votes · aggregated floor counts",
        "https://voteview.com/static/data/out/rollcalls/HSall_rollcalls.csv",
    ),
    "m4.csv": (
        "M4 competition · Hourly-train",
        "https://cdn.jsdelivr.net/gh/Mcompetitions/M4-methods@master/Dataset/Train/Hourly-train.csv",
    ),
    "bike.zip": (
        "Fanaee-T · UCI Bike Sharing",
        "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip",
    ),
    "beijing.zip": (
        "Chen · UCI Beijing PM2.5",
        "https://archive.ics.uci.edu/static/public/381/beijing+pm2+5+data.zip",
    ),
    "en.zip": (
        "NLTK · Gutenberg selection",
        "https://cdn.jsdelivr.net/gh/nltk/nltk_data@gh-pages/packages/corpora/gutenberg.zip",
    ),
}
ZH = ("23863", "23962", "23910", "24032", "24264")
for k in ZH:
    SOURCES["cn" + k + ".txt"] = (
        f"Project Gutenberg · eBook {k}",
        f"https://www.gutenberg.org/cache/epub/{k}/pg{k}.txt",
    )


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()
