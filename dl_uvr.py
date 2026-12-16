import urllib.request, os, time

BASE = "https://www.modelscope.cn/models/XXXXRT/GPT-SoVITS-Pretrained/resolve/master/"
url = BASE + "uvr5_weights.zip"
out = "uvr5_weights.zip"
t0 = time.time()
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req, timeout=120) as r, open(out, "wb") as f:
    got = 0
    while True:
        chunk = r.read(1024 * 1024)
        if not chunk:
            break
        f.write(chunk)
        got += len(chunk)
        if got % (50 * 1024 * 1024) < 1024 * 1024:
            print(f"{got/1024/1024:.0f} MB", flush=True)
print(f"DONE {got/1024/1024:.1f} MB in {time.time()-t0:.0f}s", flush=True)
