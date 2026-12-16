import json, sys, urllib.request

def get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.load(r)

for q in sys.argv[1:]:
    print("==", q)
    try:
        d = get(f"https://huggingface.co/api/models?search={q}&limit=25&sort=downloads&direction=-1")
    except Exception as e:
        print("  ERR", e)
        continue
    for m in d:
        print(f"  {m['modelId']:<60} {m.get('downloads')}  {m.get('pipeline_tag')}  {m.get('lastModified','')[:10]}")
