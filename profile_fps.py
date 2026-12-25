import sys, time, statistics
from collections import defaultdict
from ar_wordsearch.app import load_words, make_engine
from ar_wordsearch.detect import GridDetector
from ar_wordsearch.preprocess import Preprocessor
from ar_wordsearch.source import VideoSource

src = sys.argv[1] if len(sys.argv) > 1 else "laptop"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 600
words = load_words("words.txt")
source = VideoSource(src, False, phone_url=None, phone_index=1, camera_index=0,
                     width=1280, height=720, loop=False)
pre = Preprocessor("background", blur_ratio=0.3)
engine = make_engine(words, GridDetector())
rows = defaultdict(lambda: defaultdict(list))
t_start = time.perf_counter()
for i in range(n):
    t0 = time.perf_counter()
    frame = source.read()
    if frame is None:
        break
    t1 = time.perf_counter()
    packet = pre(frame, i, t1 - t_start)
    t2 = time.perf_counter()
    state, *_ = engine.step(packet)
    t3 = time.perf_counter()
    r = rows[getattr(state, "value", str(state))]
    r["capture"].append((t1 - t0) * 1000)
    r["preprocess"].append((t2 - t1) * 1000)
    r["engine"].append((t3 - t2) * 1000)
    r["total"].append((t3 - t0) * 1000)
source.release()
print(f"{'state':<8}{'frames':>7}{'capture':>9}{'preproc':>9}{'engine':>9}{'total':>8}{'FPS':>7}")
for st, r in rows.items():
    med = {k: statistics.median(v) for k, v in r.items()}
    print(f"{st:<8}{len(r['total']):>7}{med['capture']:>9.1f}{med['preprocess']:>9.1f}"
          f"{med['engine']:>9.1f}{med['total']:>8.1f}{1000 / med['total']:>7.1f}")
