from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
import re
from datetime import datetime
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"}

def fetch(record):
    out = dict(record)
    out["accessed_at"] = datetime.now().astimezone().isoformat()
    try:
        r = requests.get(record["url"], headers=HEADERS, timeout=40)
        out.update(status=r.status_code, final_url=r.url, sha256=hashlib.sha256(r.content).hexdigest())
        soup = BeautifulSoup(r.text, "html.parser")
        out["title"] = soup.title.get_text(" ", strip=True) if soup.title else ""
        for node in soup(["script", "style", "noscript", "svg"]):
            node.decompose()
        lines = [re.sub(r"[ \t]+", " ", x).strip() for x in soup.get_text("\n").splitlines()]
        text = "\n".join(x for x in lines if x)
        (ROOT / (record["id"] + ".txt")).write_text(text, encoding="utf-8")
        links = [{"text":a.get_text(" ",strip=True), "href":a.get("href")} for a in soup.find_all("a",href=True)]
        (ROOT / (record["id"] + ".links.json")).write_text(json.dumps(links, ensure_ascii=False, indent=2),encoding="utf-8")
        out.update(chars=len(text), text_file=record["id"] + ".txt")
    except Exception as e:
        out["error"] = str(e)
    return out

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("manifest")
    args=p.parse_args()
    records=json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    results=list(ThreadPoolExecutor(6).map(fetch,records))
    output=ROOT/(Path(args.manifest).stem+".results.json")
    output.write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding="utf-8")
    for row in results:
        print(json.dumps(row,ensure_ascii=False))
