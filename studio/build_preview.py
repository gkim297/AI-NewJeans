"""Package the studio with its media and synthesizer as an offline HTML file."""
import argparse
import base64
from pathlib import Path
import re

STUDIO = Path(__file__).resolve().parent


def standalone(destination):
    html = (STUDIO / "index.html").read_text("utf-8-sig")
    css = (STUDIO / "studio.css").read_text("utf-8-sig")
    html = html.replace('<link rel="stylesheet" href="studio.css">', f"<style>{css}</style>")

    def script(match):
        path = STUDIO / match[1]
        text = path.read_text("utf-8-sig").replace("</script", r"<\/script")
        return "<script" + match[2] + ">" + text + "</script>"

    html = re.sub(r'<script src="([^"]+)"([^>]*)></script>', script, html)
    worker = (STUDIO / "worker-body.js").read_text("utf-8-sig")
    html = html.replace("</body>", f'<script type="text/plain" id="render-worker-source">{worker}</script></body>')
    def media(match):
        data = base64.b64encode((STUDIO / match[1]).read_bytes()).decode("ascii")
        return f'src="data:audio/wav;base64,{data}"'
    html = re.sub(r'src="(comparison/[^"]+\.wav)"', media, html)
    destination.write_text(html, encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("destination", type=Path)
    standalone(cli.parse_args().destination)
