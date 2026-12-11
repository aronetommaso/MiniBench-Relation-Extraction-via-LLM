"""Verify the offline editorial edition and capture the full slide deck in Chromium."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from browser_check import DevTools, target_for


def verify(client, source, screenshots):
    for domain in ("Network", "Runtime", "Page"):
        client.call(domain + ".enable")
    client.call("Network.setBlockedURLs", urls=["http://*", "https://*"])
    client.call("Network.emulateNetworkConditions", offline=True, latency=0, downloadThroughput=0, uploadThroughput=0)
    client.call("Page.navigate", url=source.as_uri())
    client.wait("typeof sections !== 'undefined' && sections.length === 26 && !!document.querySelector('.frame-cover h1')")
    geometry = []
    for width, height in ((1920, 1080), (1366, 768)):
        client.call("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)
        folder = screenshots / f"{width}x{height}"
        folder.mkdir(parents=True, exist_ok=True)
        for index in range(26):
            client.script(f"setView({index})")
            client.wait("!!document.querySelector('.frame h1') && !document.querySelector('.live-error:not([hidden])')")
            key = client.script("sections[state.index][0]")
            if key == "lab":
                client.wait("!!document.querySelector('.lab-center h3')")
            status = client.script("""(() => {
                const exhibit = document.querySelector('.slide-content').lastElementChild;
                const end = document.querySelector('.slide-footer').getBoundingClientRect().top;
                return [Math.round(end - exhibit.getBoundingClientRect().bottom), document.documentElement.scrollWidth];
            })()""")
            if status[0] < -1 or status[1] > width + 1:
                geometry.append((width, index + 1, key, status))
            client.capture(folder / f"{index+1:02d}-{key}.png")
    client.script("go('sensitivity')")
    client.wait("document.querySelector('.headline-pair')?.textContent.includes('24.25%')")
    client.script("[...document.querySelectorAll('button')].find(x=>x.textContent==='Micro F1').click()")
    client.wait("document.querySelector('.headline-pair')?.textContent.includes('18.45%')")
    client.script("go('aoe')")
    client.wait("document.querySelector('.frame-aoe .figure')?.querySelectorAll('.method-label').length === 6")
    client.script("[...document.querySelectorAll('button')].find(x=>x.textContent==='Row F1').click()")
    client.wait("document.querySelector('.frame-aoe .chart-heading')?.textContent.includes('Row F1')")
    client.script("researchDrawer('aoe')")
    client.wait("document.querySelector('.research-drawer')?.innerText.includes('Query Explorer')")
    client.script("document.querySelector('.research-drawer').close()")
    client.script("lab(TQ,15)")
    expected = "List the P@1 performance of the proposed methods in the paper on the TimeQuestions dataset."
    client.wait("document.querySelector('.lab-query blockquote')?.textContent === " + json.dumps(expected))
    client.wait("document.querySelector('.lab-center')?.innerText.includes('Recent search query')")
    client.script("document.querySelector('.event-track button:last-child').click()")
    client.wait("document.querySelector('.lab-status')?.textContent.includes('Event 44')")
    assert client.script("document.querySelector('.lab-query blockquote').textContent") == expected
    client.script("lab(DOC,null)")
    client.wait("document.querySelector('.lab-query blockquote')?.textContent.startsWith('Extract all supported relations')")
    client.script("document.querySelector('.lab-query button').click()")
    client.wait("document.querySelector('dialog pre')?.textContent.includes('allowed relation types')")
    client.script("document.querySelector('dialog').close()")
    client.script("caseSheet(TQ)")
    client.wait("document.querySelector('dialog')?.innerText.includes('Aligned rows')")
    client.script("document.querySelector('dialog').close()")
    client.script("researchDrawer('docred')")
    client.wait("document.querySelector('.research-drawer')?.innerText.includes('Query Explorer')")
    client.script("document.querySelector('.research-drawer').close()")
    client.script("go('cover')")
    client.call("Emulation.setDeviceMetricsOverride", width=390, height=844, deviceScaleFactor=1, mobile=False)
    assert client.script("document.documentElement.scrollWidth <= 391")
    assert client.script("research.rows.length === 852 && research.gallery.length === 18 && research.gallery_events === 914")
    assert not client.external, client.external
    assert not client.exceptions, client.exceptions
    assert not geometry, f"Slide layout exceeds the desktop canvas: {geometry}"
    print("26 slides at both desktop sizes. Verified exact AOE and DocRED user queries, replay, and exploration offline.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--screenshots", type=Path, required=True)
    parser.add_argument("--chrome", type=Path, default=Path("C:/Program Files/Google/Chrome/Application/chrome.exe"))
    args = parser.parse_args()
    with TemporaryDirectory(prefix="minibench-editorial-", ignore_cleanup_errors=True) as temp:
        base = Path(temp)
        profile = base / "profile"
        portable = base / "portable"
        portable.mkdir()
        copy = portable / args.report.name
        shutil.copyfile(args.report, copy)
        process = subprocess.Popen([str(args.chrome), "--headless=new", "--disable-gpu", "--no-sandbox",
                                    "--disable-background-networking", "--no-first-run",
                                    "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost",
                                    "--remote-debugging-port=0", f"--user-data-dir={profile}", "about:blank"],
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        client = None
        try:
            client = DevTools(*target_for(profile))
            verify(client, copy, args.screenshots)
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


if __name__ == "__main__":
    main()
