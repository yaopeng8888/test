import urllib.request, json

def api(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return json.loads(urllib.request.urlopen(req, timeout=30).read())

# list files inside uvr5_weights directory of the known repo
d = api("https://www.modelscope.cn/api/v1/models/XXXXRT/GPT-SoVITS-Pretrained/repo/files?Revision=master&Root=uvr5_weights")
files = d.get("Data", {}).get("Files", [])
print(f"uvr5_weights entries: {len(files)}")
for f in files:
    print(f"  {f.get('Name'):60} {f.get('Size',0)/1024/1024:9.1f} MB  tree={f.get('Type')=='tree'}")
