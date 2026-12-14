import threading
import time

import numpy as np
import pytest


def test_threads_same_result(embedder, cats):
    out = [None] * 4

    def work(i):
        out[i] = embedder.embed(cats)

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for e in out:
        np.testing.assert_allclose(e, out[0], atol=1e-5)


def test_gil_released(embedder, speech):
    # with the GIL held during the call, this thread would stop for the whole call
    done = threading.Event()

    def work():
        embedder.embed_batch([speech] * 8)
        done.set()

    stamps = []
    start = time.perf_counter()
    t = threading.Thread(target=work)
    t.start()
    while not done.is_set():
        stamps.append(time.perf_counter())
    t.join()
    total = time.perf_counter() - start
    if total < 0.05:
        pytest.skip(f"the call took {total * 1000:.0f} ms, too short to tell")
    assert np.diff(stamps).max() < total / 2
