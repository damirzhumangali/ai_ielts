"""Index the existing licensed WordNet graph to retrieve terms from descriptions."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from concept_clues import INDEX, Normalizer


def build(graph_path, output):
    with gzip.open(graph_path, "rt",encoding="utf8") as source:
        graph = json.load(source)
    normalizer = Normalizer(graph["nodes"],graph["exceptions"])
    postings = defaultdict(list)
    lengths = np.zeros(len(graph["nodes"]),dtype="uint16")
    for i, gloss in enumerate(graph["glosses"]):
        if not gloss or graph["nodes"][i][7]:
            continue
        terms = normalizer.terms(gloss)
        lengths[i] = len(terms)
        for term in terms:
            postings[term].append(i)
    terms = sorted(postings)
    starts = np.zeros(len(terms)+1,dtype="int32")
    np.cumsum([len(postings[t]) for t in terms],out=starts[1:])
    np.savez_compressed(output, terms=np.frombuffer("\n".join(terms).encode(),dtype="uint8"),
                        starts=starts, postings=np.array([i for t in terms for i in postings[t]],dtype="int32"),
                        lengths=lengths)
    print(f"{np.count_nonzero(lengths)} indexed senses, {len(terms)} terms, {output.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph",type=Path,default=ROOT/"data"/"lexical_graph.json.gz")
    parser.add_argument("--output",type=Path,default=INDEX)
    args=parser.parse_args()
    build(args.graph,args.output)
