"""HTML cards with highlighted words, for notebooks."""
import html
import re

PALETTE = dict(blue="#cce3fd", orange="#fde3d3", ink="#191919", ink2="#666666", font="system-ui, -apple-system, Segoe UI, sans-serif")


def highlight(text, rules):
    """rules: [(compiled regex, css style)], applied in order; earlier rules win on overlaps."""
    spans = []
    for rx, style in rules:
        if rx is None: continue
        spans += [(m.start(), m.end(), style) for m in rx.finditer(text)]
    spans.sort(key=lambda s: s[0]); out, pos = [], 0
    for a, b, style in spans:
        if a < pos: continue
        out.append(html.escape(text[pos:a])); out.append(f"<span style='{style}'>{html.escape(text[a:b])}</span>"); pos = b
    out.append(html.escape(text[pos:]))
    return "".join(out)


def card(title, meta, text_html):
    return (f"<div style='border:1px solid rgba(127,127,127,.25);border-radius:8px;padding:8px 12px;margin:4px 0;"
            f"font-family:{PALETTE['font']}'><div style='font-size:12px;color:{PALETTE['ink2']}'><b>{html.escape(title)}</b>"
            f"{' · ' + meta if meta else ''}</div><div style='font-size:13.5px;line-height:1.5;margin-top:4px;white-space:pre-wrap'>{text_html}</div></div>")


def grid(cards, min_width=420):
    return f"<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax({min_width}px,1fr));gap:8px'>{''.join(cards)}</div>"
