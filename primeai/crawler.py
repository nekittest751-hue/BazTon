"""Small, conservative text collector for sources explicitly supplied by the user.

This is not a search engine. It does not bypass logins, paywalls, robots.txt,
rate limits, or access controls. Add only sources whose terms permit reuse.
"""
import argparse
import time
from collections import deque
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup

USER_AGENT = "PrimeAIResearchBot/1.0 (+personal research; contact: project owner)"
MAX_BYTES = 1_000_000

def allowed_by_robots(url: str, session: requests.Session) -> bool:
    parts = urlparse(url)
    robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
    parser = RobotFileParser()
    parser.set_url(robots_url)
    try:
        response = session.get(robots_url, timeout=8, headers={"User-Agent": USER_AGENT})
        if response.status_code == 404:
            return True
        if response.status_code >= 400:
            return False
        parser.parse(response.text.splitlines())
        return parser.can_fetch(USER_AGENT, url)
    except requests.RequestException:
        return False

def extract_page(url: str, session: requests.Session):
    response = session.get(url, timeout=12, headers={"User-Agent": USER_AGENT}, stream=True)
    response.raise_for_status()
    content_type = response.headers.get("content-type", "").lower()
    if "text/html" not in content_type:
        return "", []
    chunks = []
    size = 0
    for chunk in response.iter_content(16384):
        size += len(chunk)
        if size > MAX_BYTES:
            break
        chunks.append(chunk)
    html = b"".join(chunks).decode(response.encoding or "utf-8", errors="replace")
    soup = BeautifulSoup(html, "html.parser")
    for node in soup(["script", "style", "nav", "footer", "header", "noscript", "form"]):
        node.decompose()
    text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    links = []
    for anchor in soup.find_all("a", href=True):
        target = urljoin(url, anchor["href"]).split("#", 1)[0]
        if urlparse(target).scheme in ("http", "https"):
            links.append(target)
    return text, links

def crawl(seeds, output, max_pages=10, delay=2.0):
    session = requests.Session()
    queue = deque(seeds)
    seen = set()
    allowed_hosts = {urlparse(url).netloc for url in seeds}
    documents = []
    while queue and len(seen) < max(1, min(max_pages, 30)):
        url = queue.popleft()
        if url in seen:
            continue
        parts = urlparse(url)
        if parts.scheme not in ("http", "https") or parts.netloc not in allowed_hosts:
            continue
        seen.add(url)
        if not allowed_by_robots(url, session):
            print(f"Skipped (robots/access policy): {url}", flush=True)
            continue
        try:
            text, links = extract_page(url, session)
            if len(text) >= 500:
                documents.append(f"\n\n[Source: {url}]\n{text}")
                print(f"Collected {len(text)} chars: {url}", flush=True)
            for link in links:
                if urlparse(link).netloc in allowed_hosts and link not in seen:
                    queue.append(link)
        except requests.RequestException as exc:
            print(f"Skipped {url}: {exc}", flush=True)
        time.sleep(max(1.0, delay))
    with open(output, "w", encoding="utf-8") as file:
        file.write("\n".join(documents))
    print(f"Saved {len(documents)} documents to {output}", flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("urls", nargs="+", help="Explicit public URLs to start from")
    parser.add_argument("--out", default="data/train.txt")
    parser.add_argument("--max-pages", type=int, default=10)
    parser.add_argument("--delay", type=float, default=2.0)
    args = parser.parse_args()
    crawl(args.urls, args.out, args.max_pages, args.delay)
