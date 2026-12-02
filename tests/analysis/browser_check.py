"""Run offline report navigation checks in the locally installed Microsoft Edge."""

import argparse
from base64 import b64decode, b64encode
import json
from pathlib import Path
import secrets
import socket
import struct
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from urllib.request import urlopen


class DevTools:
    def __init__(self, port, path):
        self.socket = socket.create_connection(("127.0.0.1", port), timeout=15)
        self.stream = self.socket.makefile("rb")
        self.sequence = 0
        self.external = []
        self.exceptions = []
        key = b64encode(secrets.token_bytes(16)).decode()
        self.socket.sendall((f"GET {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                             f"Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\n"
                             "Sec-WebSocket-Version: 13\r\n\r\n").encode())
        if b"101" not in self.stream.readline():
            raise RuntimeError("local DevTools did not upgrade its connection")
        while self.stream.readline() != b"\r\n":
            pass

    def close(self):
        self.stream.close()
        self.socket.close()

    def frame(self, body, opcode=1):
        mask = secrets.token_bytes(4)
        n = len(body)
        size = bytes([0x80 | n]) if n < 126 else b"\xfe" + struct.pack("!H", n) if n < 65536 else b"\xff" + struct.pack("!Q", n)
        self.socket.sendall(bytes([0x80 | opcode]) + size + mask + bytes(v ^ mask[i % 4] for i, v in enumerate(body)))

    def receive(self):
        fragments = []
        while True:
            prefix = self.stream.read(2)
            if len(prefix) != 2 or prefix[0] & 15 == 8:
                raise RuntimeError("local DevTools connection closed")
            opcode = prefix[0] & 15
            n = prefix[1] & 127
            if n in (126, 127):
                n = struct.unpack("!H" if n == 126 else "!Q", self.stream.read(2 if n == 126 else 8))[0]
            body = self.stream.read(n)
            if opcode == 9:
                self.frame(body, 10)
                continue
            fragments.append(body)
            if prefix[0] & 0x80:
                return json.loads(b"".join(fragments))

    def call(self, method, **params):
        self.sequence += 1
        self.frame(json.dumps({"id": self.sequence, "method": method, "params": params}).encode())
        while True:
            msg = self.receive()
            if "id" in msg:
                if "error" in msg:
                    raise RuntimeError(msg["error"])
                return msg.get("result", {})
            if msg.get("method") == "Network.requestWillBeSent":
                url = msg["params"]["request"]["url"]
                if url.startswith(("http://", "https://")):
                    self.external.append(url)
            if msg.get("method") == "Runtime.exceptionThrown":
                self.exceptions.append(msg["params"]["exceptionDetails"])

    def script(self, expression):
        result = self.call("Runtime.evaluate", expression=expression, returnByValue=True)
        if "exceptionDetails" in result:
            raise RuntimeError(result["exceptionDetails"])
        return result["result"].get("value")

    def wait(self, expression):
        end = perf_counter() + 15
        last = None
        while perf_counter() < end:
            try:
                value = self.script(expression)
                if value:
                    return value
            except RuntimeError as err:
                last = err
            sleep(.06)
        raise AssertionError(f"browser did not satisfy {expression}. Last error: {last}; page exceptions: {self.exceptions}")

    def capture(self, path):
        path.write_bytes(b64decode(self.call("Page.captureScreenshot", format="png")["data"]))


def target_for(profile):
    active = profile / "DevToolsActivePort"
    for _ in range(150):
        if active.is_file():
            port = int(active.read_text().splitlines()[0])
            with urlopen(f"http://127.0.0.1:{port}/json/list", timeout=5) as response:
                target = next(item for item in json.load(response) if item["type"] == "page")
            return port, "/" + target["webSocketDebuggerUrl"].split("/", 3)[-1]
        sleep(.1)
    raise RuntimeError("Edge did not expose a local debug target")


def verify(client, report, screenshots, large=False):
    for enable in ("Page", "Runtime", "Network"):
        client.call(enable + ".enable")
    client.call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
    client.call("Emulation.setDeviceMetricsOverride", width=1440, height=1000, deviceScaleFactor=1, mobile=False)
    started = perf_counter()
    client.call("Page.navigate", url=report.resolve().as_uri())
    client.wait("document.querySelector('h1')?.textContent === 'Experiment overview'")
    opening = perf_counter() - started
    assert client.script("document.body.innerText.includes('SYNTHETIC DEMONSTRATION')")
    client.script("""(() => {
        const d=[...document.querySelectorAll('label')].find(x=>x.textContent.startsWith('Dataset'));
        d.querySelector('select').value='aoe';
        d.querySelector('select').dispatchEvent(new Event('change'));
    })()""")
    client.wait("location.hash.includes('dataset=aoe') && document.querySelectorAll('.heatmap').length === 1")
    if screenshots:
        client.capture(screenshots / "overview-desktop.png")
    link = client.wait("document.querySelector('.heatmap .heat a')?.href")
    started = perf_counter()
    client.call("Page.navigate", url=link)
    client.wait("document.querySelector('h2')?.textContent && document.body.innerText.includes('Gold versus prediction')")
    drilldown = perf_counter() - started
    assert client.script("document.querySelectorAll('.matrix th').length >= 9")
    cell = client.wait("[...document.querySelectorAll('.matrix a')].find(a=>a.href.includes('cell='))?.href")
    client.call("Page.navigate", url=cell)
    client.wait("document.querySelector('#inspector')?.innerText.includes('Cell inspector')")
    if screenshots:
        client.capture(screenshots / "cell-inspector.png")
    source = client.wait("[...document.querySelectorAll('#inspector a')].find(a=>a.textContent==='Search source documents')?.href")
    trace = client.wait("[...document.querySelectorAll('#inspector a')].find(a=>a.textContent==='Open recorded execution trace')?.href")
    client.call("Page.navigate", url=source)
    doc = client.wait("[...document.querySelectorAll('main a')].find(a=>a.textContent==='Open and search source')?.href")
    client.call("Page.navigate", url=doc)
    client.wait("document.querySelector('h1')?.textContent === 'Original source'")
    assert client.script("!document.querySelector('img') && !window.fixtureExecuted")
    client.call("Page.navigate", url=trace)
    client.wait("!!document.querySelector('.event')")
    client.script("document.querySelector('.event').open=true")
    request = client.wait("[...document.querySelectorAll('main a')].find(a=>a.textContent==='Request ledger')?.href")
    client.call("Page.navigate", url=request)
    client.wait("document.body.innerText.includes('Provider input')")
    raw_request = client.wait("[...document.querySelectorAll('main a')].find(a=>a.textContent==='Open request')?.href")
    client.call("Page.navigate", url=raw_request)
    client.wait("[...document.querySelectorAll('.event')].some(e=>e.open && e.querySelector('summary').textContent.includes('generation request'))")
    client.script("""[...document.querySelectorAll('.event[open] details')].find(e=>e.querySelector('summary')?.textContent==='Recorded payload')?.setAttribute('open','')""")
    raw_page = client.wait("""[...document.querySelectorAll('.event[open] a')].find(a=>a.textContent==='Open recorded payload' || a.textContent==='Open searchable payload')?.href""")
    client.call("Page.navigate", url=raw_page)
    client.wait("document.querySelector('h1')?.textContent === 'Recorded payload'")
    text_length = client.script("document.querySelector('main pre')?.textContent.length")
    assert text_length and (not large or text_length > 100_000), text_length
    if not large:
        for name, title in (("rlm", "Execution tree"), ("memagent", "Memory evolution"), ("deepread", "Observed source coverage")):
            root = report.resolve().as_uri()
            client.call("Page.navigate", url=root + "#view=trace-explorer")
            client.wait("document.querySelector('h1')?.textContent === 'Trace explorer'")
            href = client.wait(f"[...document.querySelectorAll('main tbody tr')].find(r=>r.textContent.toLowerCase().includes('{name}'))?.querySelector('a')?.href")
            client.call("Page.navigate", url=href)
            view = client.wait(f"[...document.querySelectorAll('main a')].find(a=>a.textContent==={json.dumps(title)})?.href")
            client.call("Page.navigate", url=view)
            client.wait(f"[...document.querySelectorAll('main h2')].some(h=>h.textContent==={json.dumps(title)})")
            if screenshots:
                client.capture(screenshots / (name+"-trace.png"))
    if not large:
        for view in ("leaderboard", "aoe-analysis", "docred-analysis", "dataset", "efficiency", "statistical-analysis",
                     "error-explorer", "resource-ledger", "reproducibility", "metric-glossary"):
            client.call("Page.navigate", url=report.resolve().as_uri() + "#view=" + view)
            client.wait(f"location.hash.includes('{view}') && !!document.querySelector('main h1')")
    client.call("Emulation.setDeviceMetricsOverride", width=420, height=900, deviceScaleFactor=1, mobile=False)
    client.call("Page.navigate", url=report.resolve().as_uri())
    client.wait("document.querySelector('h1')?.textContent === 'Experiment overview'")
    assert client.script("document.documentElement.scrollWidth <= window.innerWidth")
    if screenshots:
        client.capture(screenshots / "overview-narrow.png")
    assert not client.external, client.external
    assert not client.exceptions, client.exceptions
    print(f"Offline browser workflow passed. Opening {opening:.3f}s; heatmap drill-down {drilldown:.3f}s; no HTTP requests.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--edge", type=Path, default=Path("C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe"))
    parser.add_argument("--screenshots", type=Path)
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    if args.screenshots:
        args.screenshots.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="minibench-edge-") as directory:
        profile = Path(directory)
        process = subprocess.Popen([str(args.edge), "--headless=new", "--disable-gpu",
                                    "--disable-background-networking", "--no-first-run", "--disable-extensions",
                                    "--remote-debugging-port=0", f"--user-data-dir={profile}", "about:blank"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        client = None
        try:
            client = DevTools(*target_for(profile))
            verify(client, args.report, args.screenshots, large=args.large)
        finally:
            if client:
                try:
                    client.call("Browser.close")
                except (OSError, RuntimeError):
                    pass
                client.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            sleep(.5)


if __name__ == "__main__":
    main()
