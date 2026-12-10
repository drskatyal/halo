"""Embed 3 real Base vs Fine-Tuned Epoch 2 examples into HF Space index.html, upload, and verify submission.yaml."""

import html
import json
from pathlib import Path

import yaml
from huggingface_hub import HfApi


def main() -> None:
    base = Path(r"C:\Users\Suneel\.gemini\antigravity\scratch\halo-private\competition")
    examples = json.loads((base / "data_gen" / "examples_before_after.json").read_text(encoding="utf-8"))

    blocks = []
    for i, ex in enumerate(examples, 1):
        st = ex["style"]
        st_summary = (
            f"{st.get('writingStyle')} | {st.get('findingsStructure')} | "
            f"impression={st.get('impressionStyle')} | meas={st.get('measurementFormat')} | "
            f"tone={st.get('tone')} | locale={st.get('locale')}"
        )
        b_sc = ex["base_scores"].get("overall", 0.0)
        f_sc = ex["ft_scores"].get("overall", 0.0)
        print(f"Example {i} [{ex['modality']} | {ex['region']}]: Base={b_sc:.4f} -> FT={f_sc:.4f}")
        blocks.append(
            f'<div style="border-top:1px solid #e5e7eb; padding-top:16px; margin-top:16px;">'
            f"<h3>Example {i}: {html.escape(ex['modality'])} ({html.escape(ex['region'])})</h3>"
            f"<p><strong>Preferences:</strong> <code>{html.escape(st_summary)}</code></p>"
            f"<p><strong>Dictation:</strong> {html.escape(ex['dictation'])}</p>"
            f'<div style="display:grid; grid-template-columns:1fr 1fr; gap:16px;">'
            f"<div><p><strong>Base Inkling-2-Mini</strong> (score: <code>{b_sc:.4f}</code>)</p>"
            f'<pre style="white-space:pre-wrap; max-height:360px; overflow:auto;">{html.escape(ex["base_output"])}</pre></div>'
            f"<div><p><strong>Fine-Tuned Epoch 2</strong> (score: <code>{f_sc:.4f}</code>)</p>"
            f'<pre style="white-space:pre-wrap; max-height:360px; overflow:auto; background:#ecfdf5;">{html.escape(ex["ft_output"])}</pre></div>'
            f"</div></div>"
        )

    examples_card = (
        '<div class="card"><h2>3b. Side-by-Side Held-Out Examples (Base vs. Fine-Tuned Epoch 2)</h2>'
        + "".join(blocks)
        + '</div>\n\n  <div class="card">\n    <h2>4. How to Reproduce</h2>'
    )

    idx_path = base / "writeup_space" / "index.html"
    idx_html = idx_path.read_text(encoding="utf-8")
    anchor = '<div class="card">\n    <h2>4. How to Reproduce</h2>'
    if "3b. Side-by-Side Held-Out Examples" not in idx_html:
        assert anchor in idx_html, "Anchor not found in index.html"
        idx_html = idx_html.replace(anchor, examples_card)
        idx_path.write_text(idx_html, encoding="utf-8")

    sub = yaml.safe_load((base / "submission.yaml").read_text(encoding="utf-8"))
    assert sub["schema"] == 1 and sub["track"] == "ft-inkling" and sub["final_review"] is True
    assert sub["finetune"]["post"].startswith("https://x.com/SanyamKatyal92/status/")
    print("submission.yaml verified! post=", sub["finetune"]["post"])

    api = HfApi()
    api.upload_file(
        path_or_fileobj=str(idx_path),
        path_in_repo="index.html",
        repo_id="sanyamkatyal/inkling2-mini-geminireporter-writeup",
        repo_type="space",
    )
    print("Updated HF Space: https://huggingface.co/spaces/sanyamkatyal/inkling2-mini-geminireporter-writeup")


if __name__ == "__main__":
    main()
