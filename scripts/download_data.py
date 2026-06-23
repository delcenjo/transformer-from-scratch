"""Download the tiny Shakespeare corpus used for training."""

import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
DEST = Path(__file__).resolve().parents[1] / "data" / "input.txt"


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(URL, DEST)
    print(f"downloaded {DEST.stat().st_size} bytes -> {DEST}")


if __name__ == "__main__":
    main()
