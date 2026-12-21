"""Resident HPC OpenVLA worker, isolated from Isaac Sim's Python dependencies."""

import json
import os
import sys

from VLA.reader_inputs import Shelf, read, manifest_default
from .dialogue import Dialogue
from .intent import Intent
from VLA.reader_model import ReaderModel
from IK_controller.book_sampling import BookSampling


def main():
    stream = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)

    def send(r):
        print(json.dumps(r, ensure_ascii=False), file=stream, flush=True)

    manifest = manifest_default()
    scene = read(manifest)
    pool = BookSampling(scene)
    shelf = Shelf(scene, pool.snapshot()["temporary_decorations"])
    model = ReaderModel(manifest)
    intent = Intent(model)
    reader = Dialogue(shelf, model, intent)
    send(dict(model=model.adapter.name, weights=model.sha256))
    for line in sys.stdin:
        turn = json.loads(line)
        if turn.get("fresh"):
            reader = Dialogue(shelf, model, intent)
        shelf.paused.update(pool.snapshot()["temporary_decorations"])
        send(reader.handle(turn))


if __name__ == "__main__":
    main()
