"""Export the editable report notebook to offline HTML, without executing cells.

Optional --refresh executes only final_report.ipynb's lightweight saved-result
loading/display cells before exporting. It never executes analysis notebooks.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from html.parser import HTMLParser
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "final_report.ipynb"
OUTPUT = ROOT / "output/final_report.html"

CSS = """
:root{color-scheme:light}*{box-sizing:border-box}body{margin:0;color:#22313c;background:#eef2f5;font:16px/1.65 system-ui,'Segoe UI',sans-serif}
main{max-width:1130px;margin:32px auto;padding:32px 54px 60px;background:white;border:1px solid #dce4ea;border-radius:8px}
h1{font-size:2.15rem;line-height:1.25;color:#173f58;margin:12px 0 24px}h2{font-size:1.6rem;line-height:1.3;margin-top:44px;padding-top:16px;border-top:1px solid #d8e3eb;color:#194f6d}h3{font-size:1.18rem;margin-top:28px;color:#234a61}h4{font-size:1.02rem}
p{margin:12px 0 18px}a{color:#15618a;overflow-wrap:anywhere}blockquote{margin:20px 0;padding:12px 20px;border-left:4px solid #ba852e;background:#fff8e9}blockquote p{margin:6px 0}
.report-table{overflow:auto;margin:24px 0}table{border-collapse:collapse;width:100%;font-size:.87rem;line-height:1.5}caption{text-align:left;caption-side:top;padding:0 0 12px;font-weight:600;color:#354f61}th,td{padding:10px 12px;border-bottom:1px solid #dce4ea;text-align:left;vertical-align:top}th{background:#eaf1f6}tbody tr:nth-child(even){background:#f7f9fb}
figure{margin:28px 0}figure img{display:block;width:100%;height:auto}figcaption{font-size:.9rem;color:#455e70;line-height:1.5;margin-top:12px}code{background:#edf2f6;padding:2px 5px;border-radius:3px;overflow-wrap:anywhere}pre{white-space:pre-wrap}li{margin:8px 0}.anchor-link{display:none}.prompt{display:none}.cell{margin:0;padding:0}.output_subarea{max-width:100%}.text_cell_render{padding:0}.output_area{padding:0}
@media(max-width:700px){main{margin:0;padding:20px 18px;border:0;border-radius:0}h1{font-size:1.7rem}th,td{padding:8px}}
@media print{body{background:white;font-size:10pt}main{max-width:none;margin:0;padding:0;border:0}h2{break-after:avoid}figure{break-inside:avoid}a{color:inherit;text-decoration:none}.report-table{overflow:visible}}
"""


class _Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.images, self.external_assets, self.ids, self.anchors, self.tables = [], [], set(), [], []

    def handle_starttag(self, tag, attrs):
        d = dict(attrs)
        if "id" in d:
            self.ids.add(d["id"])
        if tag == "img":
            self.images.append(d["src"])
        if tag in ("script", "link", "iframe") or (tag == "img" and not d.get("src", "").startswith("data:")):
            self.external_assets.append((tag, d))
        if tag == "a" and d.get("href", "").startswith("#"):
            self.anchors.append(d["href"][1:])
        if tag == "table" and "data-result-table" in d:
            self.tables.append(d["data-result-table"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Refresh only the report's result-loading/display cells, then export")
    args = parser.parse_args()
    nb = nbformat.read(NOTEBOOK, as_version=4)
    if args.refresh:
        from jupyter_client import KernelManager
        from nbclient import NotebookClient
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
        nb = NotebookClient(nb, km=manager, timeout=120, resources={"metadata": {"path": str(ROOT)}}).execute()
        nbformat.write(nb, NOTEBOOK)
    nbformat.validate(nb)
    code = [c for c in nb.cells if c.cell_type == "code"]
    if any(c.execution_count is None for c in code):
        raise RuntimeError("Report outputs are missing. Run with --refresh to load the saved results.")
    if any(o.output_type == "error" for c in code for o in c.outputs):
        raise RuntimeError("A report cell has an error; resolve it before exporting.")
    # nbconvert's basic template exports rendered cells without CDN/MathJax dependencies.
    exporter = HTMLExporter(template_name="basic", exclude_input=True, exclude_input_prompt=True,
                            exclude_output_prompt=True, embed_images=True)
    fragment, _ = exporter.from_notebook_node(nb)
    document = ('<!doctype html><html lang="en"><head><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                '<title>BIOSTAT 707 Final Project — Final Report</title><style>' + CSS +
                '</style></head><body><main>' + fragment + '</main></body></html>')
    assets = _Assets()
    assets.feed(document)
    assert not assets.external_assets, "The HTML must not require external rendering assets."
    assert all(a in assets.ids for a in assets.anchors), "Broken internal link."
    images = [base64.b64decode(uri.split(",", 1)[1]) for uri in assets.images]
    for path in (ROOT / "figures/modeling").glob("*.png"):
        assert path.read_bytes() in images, f"Missing original main figure: {path.name}"
    assert len(images) >= 4
    assert "\ufffd" not in document, "Unexpected Unicode replacement character."
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(document, encoding="utf-8")
    print(f"Exported {OUTPUT.relative_to(ROOT)} ({OUTPUT.stat().st_size:,} bytes)")
    print(f"Verified {len(images)} embedded figures and {len(assets.tables)} result tables; no external rendering assets.")
    print("Executed only report-loading/display cells." if args.refresh else "No notebook cells were executed.")


if __name__ == "__main__":
    main()
