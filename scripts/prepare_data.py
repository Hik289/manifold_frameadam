"""Download the public datasets used by the experiments into data/.

usage: python scripts/prepare_data.py [--only vision,text,wordsim,movielens]

vision     MNIST, Fashion-MNIST, CIFAR-10 and CIFAR-100 (torchvision), in their torchvision layout under data/
text       the text8 corpus and its word co-occurrence counts (data/text8/cooc_m10_w8.npz)
wordsim    the word-similarity benchmarks of the eval-word-vectors collection and the word2vec analogy questions
movielens  MovieLens 100K and 1M (only used by a pilot study)
"""
import argparse
import os
import subprocess
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
WORDSIM = ["EN-MTurk-287", "EN-RG-65", "EN-MC-30", "EN-YP-130", "EN-VERB-143",              # model selection
           "EN-WS-353-ALL", "EN-SIMLEX-999", "EN-MEN-TR-3k", "EN-RW-STANFORD", "EN-MTurk-771", "EN-SimVerb-3500"]
WS_URL = "https://raw.githubusercontent.com/mfaruqui/eval-word-vectors/master/data/word-sim/{}.txt"
ANALOGY_URL = "https://raw.githubusercontent.com/tmikolov/word2vec/master/questions-words.txt"
TEXT8_URL = "http://mattmahoney.net/dc/text8.zip"
ML_URL = "https://files.grouplens.org/datasets/movielens/{}.zip"


def fetch(url, dst):
    if os.path.exists(dst):
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    print("download", url, flush=True)
    urllib.request.urlretrieve(url, dst + ".part")
    os.replace(dst + ".part", dst)
    return dst


def vision():
    import torchvision
    for cls in (torchvision.datasets.MNIST, torchvision.datasets.FashionMNIST,
                torchvision.datasets.CIFAR10, torchvision.datasets.CIFAR100):
        for train in (True, False):
            cls(DATA, train=train, download=True)


def text():
    z = fetch(TEXT8_URL, os.path.join(DATA, "text8", "text8.zip"))
    if not os.path.exists(os.path.join(DATA, "text8", "text8")):
        zipfile.ZipFile(z).extractall(os.path.join(DATA, "text8"))
    out = os.path.join(DATA, "text8", "cooc_m10_w8.npz")
    if not os.path.exists(out):
        subprocess.run([sys.executable, os.path.join(ROOT, "experiments", "build_cooc.py"),
                        "--corpus", os.path.join(DATA, "text8", "text8"), "--min_count", "10", "--window", "8",
                        "--out", out], check=True)


def wordsim():
    for name in WORDSIM:
        fetch(WS_URL.format(name), os.path.join(DATA, "wordsim", name + ".txt"))
    fetch(ANALOGY_URL, os.path.join(DATA, "wordsim", "questions-words.txt"))


def movielens():
    for name in ("ml-100k", "ml-1m"):
        z = fetch(ML_URL.format(name), os.path.join(DATA, name + ".zip"))
        if not os.path.isdir(os.path.join(DATA, name)):
            zipfile.ZipFile(z).extractall(DATA)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="vision,text,wordsim")
    for part in ap.parse_args().only.split(","):
        {"vision": vision, "text": text, "wordsim": wordsim, "movielens": movielens}[part.strip()]()
    print("data ready in", DATA)
