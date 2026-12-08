"""Look and shared components of app.py: an F1-inspired dark theme (not F1-branded: no logo, no official font).

Design tokens mirror .streamlit/config.toml (repository root). Colour roles:
  accent  racing red, interface only (buttons, the kerb stripe, the active tab): never data
  up/down the two poles of a contribution (pushed the podium estimate up / down): blue / orange, a diverging pair
          validated for colour-blind readers on the carbon surface (CVD Delta E 27.5, contrast >= 3:1)
  nodes   one hue per node label, from a validated categorical order, always with an icon and a caption, so a node's
          kind never rests on colour alone
Text always uses the text tokens, never a data colour.
"""
import html
import re
import warnings

import altair as alt
import matplotlib
import pandas as pd
import streamlit as st

matplotlib.use("Agg")       # shap/lime import pyplot outside the main thread: a GUI backend can crash the server

# st-link-analysis 0.4 warns about `labeled` on every EdgeStyle (its default is False, the check is "is not None")
warnings.filterwarnings("ignore", message="Paramter `labeled` is deprecated")

THEME = {"bg": "#15151E", "card": "#1F1F2B", "raised": "#2C2C3A", "border": "rgba(255,255,255,0.08)",
         "text": "#F3F3F5", "muted": "#9C9CAB", "faint": "#6B6B7B", "accent": "#E10600",
         "faint_text": "#8E8E9D", "accent_text": "#FF5A4F",   # text versions: 5.6:1 and 5.9:1 on bg (WCAG AA)
         "up": "#338CED", "down": "#E76624"}

# node label -> (colour, icon); categorical slots in a fixed order, Status as a neutral (it is metadata). Icons are
# from the set streamlit-cytoscape bundles; st-link-analysis has a larger set (ICON_LINK)
NODE_STYLE = {"Driver": ("#338CED", "person"), "Constructor": ("#E76624", "factory"), "Race": ("#00A888", "flag"),
              "Circuit": ("#D28E05", "place"), "Season": ("#9887EF", "folder"),
              "Result": ("#E24D8B", "badge"), "Qualifying": ("#0AAC23", "analytics"),
              "PitStop": ("#EB6263", "directions_car"), "Status": ("#8A8A99", "description")}
ICON_LINK = {"Constructor": "groups", "Circuit": "location_on", "Season": "calendar_month", "Result": "emoji_events",
             "Qualifying": "timer", "PitStop": "build", "Status": "info"}

GRAPH_H = 560                # height of every graph drawing (px)

CSS = f"""
<style>
/* numbers line up in tables and metrics */
[data-testid="stMetricValue"], [data-testid="stDataFrame"], .tnum {{ font-variant-numeric: tabular-nums; }}
/* header: eyebrow, title, kerb stripe */
.hdr-eyebrow {{ color: {THEME['accent_text']}; font-weight: 700; font-size: 0.75rem; letter-spacing: 0.16em;
               text-transform: uppercase; margin-bottom: 0.25rem; }}
.hdr-title {{ font-size: 2.25rem; font-weight: 700; letter-spacing: -0.01em; line-height: 1.1; margin: 0; }}
.hdr-sub {{ color: {THEME['muted']}; font-size: 1rem; margin: 0.375rem 0 0.75rem; }}
.kerb {{ height: 6px; border-radius: 2px; margin-bottom: 1.5rem;
        background: repeating-linear-gradient(90deg, {THEME['accent']} 0 28px, {THEME['text']} 28px 56px); }}
/* metric tiles: card with a thin accent rule */
[data-testid="stMetric"] {{ background: {THEME['card']}; border: 1px solid {THEME['border']};
                           border-left: 3px solid {THEME['accent']}; border-radius: 0.5rem; padding: 0.75rem 1rem; }}
[data-testid="stMetricLabel"] p {{ color: {THEME['muted']}; text-transform: uppercase; letter-spacing: 0.08em;
                                  font-size: 0.75rem; font-weight: 600; }}
/* model id chip above each answer */
.chip {{ display: inline-block; background: {THEME['raised']}; color: {THEME['text']}; border-radius: 0.25rem;
        padding: 0.125rem 0.5rem; font: 600 0.75rem monospace; letter-spacing: 0.02em; margin-bottom: 0.5rem; }}
.meta {{ color: {THEME['faint_text']}; font-size: 0.8rem; font-variant-numeric: tabular-nums; }}
/* probability bar: track, fill, threshold tick */
.pbar {{ position: relative; height: 12px; background: {THEME['raised']}; border-radius: 4px; margin: 0.5rem 0 1.75rem; }}
.pbar-fill {{ height: 100%; border-radius: 4px; }}
.pbar-tick {{ position: absolute; top: -6px; width: 2px; height: 24px; background: {THEME['text']}; }}
.pbar-lbl {{ position: absolute; top: 20px; transform: translateX(-50%); color: {THEME['muted']}; font-size: 0.75rem;
            white-space: nowrap; }}
/* legend of input sources (under the form) */
.legend {{ margin: 0.25rem 0 1rem; }}
.legend span {{ margin-right: 1.5rem; color: {THEME['muted']}; font-size: 0.85rem; }}
.legend b {{ color: {THEME['text']}; font-weight: 600; }}
/* entity cache: slot / value rows */
.kv {{ display: flex; justify-content: space-between; gap: 0.75rem; padding: 0.375rem 0;
      border-bottom: 1px solid {THEME['border']}; font-size: 0.875rem; }}
.kv span {{ color: {THEME['muted']}; }}
.kv b {{ font-weight: 600; text-align: right; }}
/* welcome card */
.welcome {{ background: {THEME['card']}; border: 1px solid {THEME['border']}; border-radius: 0.5rem;
           padding: 1.25rem 1.5rem; margin-bottom: 1rem; }}
.welcome h4 {{ margin: 0 0 0.25rem; font-weight: 700; }}
.welcome p {{ color: {THEME['muted']}; margin: 0; }}
/* start lights on the welcome card: five red lights come on one by one, then go out (lights out), once */
.lights {{ display: flex; gap: 0.5rem; margin-bottom: 0.875rem; }}
.lights i {{ width: 14px; height: 14px; border-radius: 50%; background: {THEME['raised']};
            animation: light 3.2s steps(1, end) 1 forwards; }}       /* all five go out together at 3.2 s */
.lights i:nth-child(2) {{ animation-delay: 0.35s; animation-duration: 2.85s; }}
.lights i:nth-child(3) {{ animation-delay: 0.7s; animation-duration: 2.5s; }}
.lights i:nth-child(4) {{ animation-delay: 1.05s; animation-duration: 2.15s; }}
.lights i:nth-child(5) {{ animation-delay: 1.4s; animation-duration: 1.8s; }}
@keyframes light {{ 0% {{ background: {THEME['accent']}; box-shadow: 0 0 10px {THEME['accent']}; }}
                   100% {{ background: {THEME['raised']}; box-shadow: none; }} }}
@media (prefers-reduced-motion: reduce) {{ .lights i {{ animation: none; }} }}

/* ---------- broadcast-style pieces: slanted labels, timing-tower rows, chequered finish line ---------- */
.slant {{ display: inline-block; background: {THEME['accent']}; color: #fff; font-weight: 700; font-size: 0.72rem;
         letter-spacing: 0.12em; text-transform: uppercase; padding: 0.2rem 0.9rem 0.2rem 0.6rem;
         clip-path: polygon(0 0, 100% 0, calc(100% - 8px) 100%, 0 100%); }}
.sec-title {{ display: flex; align-items: center; gap: 0.75rem; margin: 1.5rem 0 0.25rem; }}
.sec-title h3 {{ margin: 0; padding: 0; font-size: 1.25rem; font-weight: 700; }}
.sec-lead {{ color: {THEME['muted']}; margin: 0.25rem 0 0.9rem; font-size: 0.95rem; max-width: 62rem; }}
.sec-lead b {{ color: {THEME['text']}; }}

/* verdict card: the estimate, the call, the race result */
.verdict {{ display: grid; grid-template-columns: auto 1fr auto; gap: 1.5rem; align-items: center;
           background: linear-gradient(100deg, {THEME['card']} 0%, {THEME['card']} 70%, {THEME['raised']} 100%);
           border: 1px solid {THEME['border']}; border-left: 6px solid {THEME['accent']}; border-radius: 0.5rem;
           padding: 1.1rem 1.5rem; margin-top: 0.5rem; }}
.v-num {{ font-size: 3.2rem; font-weight: 700; line-height: 1; font-variant-numeric: tabular-nums; }}
.v-cap {{ color: {THEME['muted']}; font-size: 0.72rem; font-weight: 700; letter-spacing: 0.12em;
         text-transform: uppercase; margin-bottom: 0.35rem; }}
.v-call {{ font-size: 1.05rem; }}
.v-call .pill {{ margin-right: 0.5rem; }}
.v-res {{ text-align: right; }}
.v-res .big {{ font-size: 1.6rem; font-weight: 700; font-variant-numeric: tabular-nums; }}
.pill {{ display: inline-block; border-radius: 999px; padding: 0.15rem 0.7rem; font-weight: 700; font-size: 0.8rem;
        letter-spacing: 0.06em; text-transform: uppercase; }}
.pill.up {{ background: {THEME['up']}; color: #0B1220; }}
.pill.flat {{ background: {THEME['raised']}; color: {THEME['text']}; }}
.pill.ok {{ background: rgba(51,140,237,0.16); color: #8EC0F7; border: 1px solid rgba(51,140,237,0.5); }}
.pill.miss {{ background: rgba(231,102,36,0.14); color: #F4A57C; border: 1px solid rgba(231,102,36,0.5); }}

/* timing tower: one row per input, from the average car to this car */
.tower {{ background: {THEME['card']}; border: 1px solid {THEME['border']}; border-radius: 0.5rem; overflow: hidden; }}
.t-row {{ display: grid; grid-template-columns: 2.2rem minmax(13rem, 1.25fr) 2fr 5.6rem 4.6rem; align-items: center;
         gap: 0.75rem; padding: 0.55rem 1rem; border-bottom: 1px solid {THEME['border']}; }}
.t-row:last-child {{ border-bottom: 0; }}
.t-row.end {{ background: {THEME['raised']}; }}
.t-pos {{ font-weight: 700; color: {THEME['muted']}; text-align: center; font-variant-numeric: tabular-nums; }}
.t-row.end .t-pos, .t-row.start .t-pos {{ color: {THEME['text']}; }}
.t-name {{ line-height: 1.2; }}
.t-name small {{ display: block; color: {THEME['muted']}; font-size: 0.8rem; }}
.t-track {{ position: relative; height: 14px; background: rgba(255,255,255,0.04); border-radius: 3px; }}
.t-seg {{ position: absolute; top: 0; height: 100%; border-radius: 3px; }}
.t-line {{ position: absolute; top: -9px; bottom: -9px; width: 6px; margin-left: -3px; opacity: 0.85;
          background: repeating-linear-gradient(180deg, {THEME['text']} 0 3px, #000 3px 6px); }}
.t-delta {{ text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }}
.t-delta.up {{ color: #8EC0F7; }} .t-delta.down {{ color: #F4A57C; }} .t-delta.zero {{ color: {THEME['faint_text']}; }}
.t-total {{ text-align: right; color: {THEME['muted']}; font-variant-numeric: tabular-nums; }}
.t-row.end .t-total {{ color: {THEME['text']}; font-weight: 700; font-size: 1.1rem; }}
.t-head {{ font-size: 0.68rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase;
          color: {THEME['faint_text']}; padding-top: 0.45rem; padding-bottom: 0.45rem; }}
.t-head .t-delta, .t-head .t-total {{ color: {THEME['faint_text']}; font-weight: 700; }}
.arrow-up {{ color: {THEME['up']}; }} .arrow-down {{ color: {THEME['down']}; }}

/* LIME: the rule cards */
.rule {{ display: grid; grid-template-columns: 1fr 8rem 8rem; gap: 1rem; align-items: center; padding: 0.6rem 1rem;
        border-bottom: 1px solid {THEME['border']}; }}
.rule:last-child {{ border-bottom: 0; }}
.rule .what {{ line-height: 1.25; }}
.rule .what small {{ display: block; color: {THEME['muted']}; font-size: 0.8rem; }}
.rule .meter {{ height: 8px; background: rgba(255,255,255,0.05); border-radius: 4px; overflow: hidden; }}
.rule .meter i {{ display: block; height: 100%; border-radius: 4px; }}
.rule .lean {{ text-align: right; font-size: 0.82rem; font-weight: 600; white-space: nowrap; }}
.callout {{ border-radius: 0.5rem; padding: 0.75rem 1rem; margin: 0.75rem 0; font-size: 0.95rem;
           background: {THEME['card']}; border: 1px solid {THEME['border']}; }}
.callout.ok {{ border-left: 4px solid {THEME['up']}; }}
.callout.miss {{ border-left: 4px solid {THEME['down']}; }}

/* chat: answer cards */
.ans-head {{ display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.6rem; }}
.slot {{ display: inline-grid; place-items: center; width: 1.6rem; height: 1.6rem; font-weight: 700; font-size: 0.85rem;
        background: {THEME['accent']}; color: #fff; clip-path: polygon(0 0, 100% 0, calc(100% - 5px) 100%, 0 100%); }}
.slot.b {{ background: {THEME['text']}; color: {THEME['bg']}; }}
.mname {{ font-weight: 700; letter-spacing: 0.01em; }}
.ans-head .meta {{ margin-left: auto; }}
.n-ok {{ font-weight: 700; font-variant-numeric: tabular-nums; border-bottom: 2px solid rgba(51,140,237,0.65); }}
.n-bad {{ font-weight: 700; color: #F4A57C; border-bottom: 2px dashed {THEME['down']}; }}
.check {{ margin-top: 0.75rem; font-size: 0.82rem; color: {THEME['muted']}; }}
.check b {{ color: {THEME['text']}; }}
.tags {{ display: flex; flex-wrap: wrap; gap: 0.4rem; margin-bottom: 0.6rem; }}
.tag {{ font-size: 0.78rem; color: {THEME['muted']}; background: {THEME['card']}; border: 1px solid {THEME['border']};
       border-radius: 999px; padding: 0.15rem 0.65rem; }}
.tag b {{ color: {THEME['text']}; font-weight: 600; }}

/* timing board: one-row results as tiles */
.board {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(9.5rem, 1fr)); gap: 0.5rem; margin: 0.5rem 0; }}
.tile {{ background: {THEME['card']}; border: 1px solid {THEME['border']}; border-top: 3px solid {THEME['accent']};
        border-radius: 0.375rem; padding: 0.55rem 0.75rem; }}
.tile span {{ display: block; color: {THEME['muted']}; font-size: 0.68rem; font-weight: 700; letter-spacing: 0.1em;
             text-transform: uppercase; }}
.tile b {{ display: block; font-size: 1.35rem; font-variant-numeric: tabular-nums; line-height: 1.25;
          overflow-wrap: anywhere; }}
.tile.text b {{ font-size: 1rem; font-weight: 600; }}
@media (max-width: 900px) {{
  .t-row {{ grid-template-columns: 1.6rem 1fr 4.6rem 4rem; }} .t-track {{ display: none; }}
  .verdict {{ grid-template-columns: 1fr; }} .v-res {{ text-align: left; }}
  .rule {{ grid-template-columns: 1fr 5.5rem; }} .rule .meter {{ display: none; }}
}}

/* SHAP for everyone: sentence rows with a chance meter */
.m-legend {{ display: flex; flex-wrap: wrap; gap: 0.5rem 1.25rem; margin: 0 0 0.6rem; font-size: 0.82rem; color: {THEME['muted']}; }}
.m-legend i {{ display: inline-block; width: 18px; height: 10px; border-radius: 2px; margin-right: 0.4rem;
              vertical-align: middle; }}
.k-fill {{ background: rgba(243,243,245,0.35); }} .k-add {{ background: {THEME['up']}; }}
.k-lost {{ background: repeating-linear-gradient(135deg, {THEME['down']} 0 3px, transparent 3px 6px); border: 1px solid {THEME['down']}; }}
.k-line {{ width: 3px !important; background: {THEME['text']}; }}
.s-row {{ display: grid; grid-template-columns: 2rem minmax(16rem, 1.6fr) 1.2fr 5rem; align-items: center; gap: 1rem;
         padding: 0.7rem 1rem; border-bottom: 1px solid {THEME['border']}; }}
.s-row:last-child {{ border-bottom: 0; }}
.s-row.end {{ background: {THEME['raised']}; }}
.s-head {{ font-size: 0.68rem; font-weight: 700; letter-spacing: 0.12em; text-transform: uppercase; color: {THEME['faint_text']};
          padding-top: 0.45rem; padding-bottom: 0.45rem; }}
.s-icon {{ text-align: center; font-size: 1.05rem; }}
.s-zero {{ color: {THEME['faint_text']}; }}
.s-text {{ line-height: 1.45; font-size: 0.95rem; }}
.s-name {{ font-weight: 700; }}
.s-tag {{ display: inline-block; margin-left: 0.4rem; font-size: 0.72rem; font-weight: 700; border-radius: 999px;
         padding: 0.05rem 0.55rem; vertical-align: 1px; }}
.s-tag.up {{ background: rgba(51,140,237,0.16); color: #8EC0F7; }}
.s-tag.down {{ background: rgba(231,102,36,0.16); color: #F4A57C; }}
.s-after {{ text-align: right; font-weight: 700; font-variant-numeric: tabular-nums; }}
.s-row.end .s-after {{ font-size: 1.15rem; }}
.meter2 {{ position: relative; height: 16px; background: rgba(255,255,255,0.05); border-radius: 4px; }}
.m-fill {{ position: absolute; left: 0; top: 0; height: 100%; background: rgba(243,243,245,0.35);
          border-radius: 4px 0 0 4px; }}
.m-add {{ position: absolute; top: 0; height: 100%; background: {THEME['up']}; }}
.m-lost {{ position: absolute; top: 0; height: 100%; border: 1px solid {THEME['down']};
          background: repeating-linear-gradient(135deg, {THEME['down']} 0 3px, transparent 3px 6px); }}
.m-line {{ position: absolute; top: -5px; bottom: -5px; width: 3px; margin-left: -1px; background: {THEME['text']};
          border-radius: 1px; }}
@media (max-width: 900px) {{ .s-row {{ grid-template-columns: 1.6rem 1fr 4rem; }} .meter2 {{ display: none; }} }}

/* the graph component renders inside the closed retrieval-trace expander, where it measures 0 px and Streamlit
   keeps that height when the expander opens: give its iframe the drawing's height */
iframe[title*="streamlit_cytoscape"], iframe[title*="st_link_analysis"] {{ min-height: {GRAPH_H}px; }}
/* graph in plain words */
.g-story ul {{ margin: 0.4rem 0 0; padding-left: 1.1rem; }}
.g-story li {{ margin: 0.1rem 0; }}
.g-story .muted {{ color: {THEME['muted']}; }}
/* the graph written out */
.written {{ background: {THEME['card']}; border: 1px solid {THEME['border']}; border-radius: 0.5rem;
           padding: 0.9rem 1.2rem; margin-top: 0.5rem; }}
.written h4 {{ margin: 0 0 0.4rem; font-size: 1rem; }}
.written ol {{ margin: 0; padding-left: 1.4rem; columns: 2 28rem; column-gap: 2.5rem; }}
.written li {{ margin: 0.15rem 0; line-height: 1.45; break-inside: avoid; }}
.written .muted {{ color: {THEME['muted']}; margin: 0.5rem 0 0; }}
/* graph legend */
.g-legend {{ display: flex; flex-wrap: wrap; gap: 0.4rem 1.1rem; margin: 0.25rem 0 0.5rem; font-size: 0.82rem;
            color: {THEME['muted']}; }}
.g-legend i {{ display: inline-block; width: 11px; height: 11px; border-radius: 50%; margin-right: 0.35rem;
              vertical-align: -1px; }}
.g-legend i.ring {{ width: 13px; height: 13px; background: transparent; border: 2px solid {THEME['text']}; }}
.g-legend b {{ color: {THEME['text']}; font-weight: 600; }}
</style>
"""


START_LIGHTS = '<div class="lights" aria-hidden="true">' + "<i></i>" * 5 + "</div>"


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def header(eyebrow, title, subtitle):
    st.markdown(f'<div class="hdr-eyebrow">{eyebrow}</div><h1 class="hdr-title">{title}</h1>'
                f'<p class="hdr-sub">{subtitle}</p><div class="kerb"></div>', unsafe_allow_html=True)


def chip(text, where=st):
    where.markdown(f'<span class="chip">{html.escape(text)}</span>', unsafe_allow_html=True)


def kv_rows(pairs, where=st):
    where.markdown("".join(f'<div class="kv"><span>{html.escape(str(k))}</span><b>{html.escape(str(v))}</b></div>'
                           for k, v in pairs), unsafe_allow_html=True)


def meta(text, where=st):
    where.markdown(f'<div class="meta">{html.escape(text)}</div>', unsafe_allow_html=True)


def prob_bar(p, threshold, where=st):
    """the estimate against the model's podium threshold: a fill (blue when it predicts a podium, grey when not)
    and a tick at the threshold, labelled; the number itself is in the metric above"""
    fill = THEME["up"] if p >= threshold else THEME["muted"]
    where.markdown(
        f'<div class="pbar" role="img" aria-label="podium probability {p:.1%}, threshold {threshold:.1%}">'
        f'<div class="pbar-fill" style="width:{max(p, 0.005):.2%};background:{fill}"></div>'
        f'<div class="pbar-tick" style="left:{threshold:.2%}"></div>'
        f'<div class="pbar-lbl" style="left:{threshold:.2%}">podium from {threshold:.1%}</div></div>',
        unsafe_allow_html=True)


def section(tag, title, lead="", where=st):
    """a broadcast-style section heading: a slanted red tag, the title, and one plain-language line under it"""
    where.markdown(f'<div class="sec-title"><span class="slant">{html.escape(tag)}</span><h3>{html.escape(title)}</h3>'
                   f'</div>' + (f'<p class="sec-lead">{lead}</p>' if lead else ""), unsafe_allow_html=True)


def tags(items, where=st):
    """small rounded tags (notes, values carried from the cache); items are (bold part, rest) or plain text"""
    if not items:
        return
    out = []
    for x in items:
        b, rest = x if isinstance(x, tuple) else ("", x)
        out.append(f'<span class="tag">' + (f"<b>{html.escape(b)}</b> " if b else "") + f"{html.escape(rest)}</span>")
    where.markdown(f'<div class="tags">{"".join(out)}</div>', unsafe_allow_html=True)


def verdict(p, threshold, call, who, result=None, right=None, where=st):
    """the estimate (big), the model's call against its podium line, and the real result when the race happened"""
    pill = '<span class="pill up">Podium</span>' if call == "podium" else '<span class="pill flat">No podium</span>'
    side = "above" if p >= threshold else "below"
    res = ""
    if result:
        mark = "" if right is None else ('<span class="pill ok">model was right</span>' if right
                                         else '<span class="pill miss">model was wrong</span>')
        res = (f'<div class="v-res"><div class="v-cap">Race result</div><div class="big">{html.escape(result)}</div>'
               f'<div style="margin-top:0.35rem">{mark}</div></div>')
    where.markdown(
        f'<div class="verdict"><div><div class="v-cap">Podium chance</div><div class="v-num">{p:.1%}</div></div>'
        f'<div class="v-call"><div class="v-cap">{html.escape(who)}</div>{pill}'
        f'{side} the model\'s podium line of <b>{threshold:.1%}</b></div>{res}</div>', unsafe_allow_html=True)


def odds(p):
    """a probability as everyday odds: 0.039 -> "about 1 in 26"; 0.36 -> "about 1 in 3" """
    if p <= 0:
        return "almost no chance"
    if p >= 0.95:
        return "almost certain"
    n = round(1 / p)
    return "about even" if n <= 2 and p >= 0.45 else f"about 1 in {n}"


def size_word(pts):
    a = abs(pts)
    return "a big effect" if a >= 5 else "a clear effect" if a >= 1.5 else "a small effect" if a >= 0.5 else \
           "almost no effect"


def _meter(a, b, top, threshold, plain=None):
    """a chance meter for one step: the chance after this step as a filled bar; the part this input added (blue) or
    took away (orange, hatched: what was lost) is marked; the dashed white tick is the podium line"""
    t, w = THEME, lambda x: f"{max(x, 0) / top:.2%}"
    lo, hi = sorted((a, b))
    keep = f'<div class="m-fill" style="width:{w(lo)}"></div>'
    if plain is not None:                     # the typical car / the final chance: one bar, no change marked
        return (f'<div class="meter2"><div class="m-fill" style="width:{w(b)};background:{plain}"></div>'
                f'<div class="m-line" style="left:{w(threshold)}"></div></div>')
    if b > a:
        change = f'<div class="m-add" style="left:{w(lo)};width:{w(hi - lo)}"></div>'
    elif b < a:
        change = f'<div class="m-lost" style="left:{w(lo)};width:{w(hi - lo)}"></div>'
    else:
        change = ""
    return (f'<div class="meter2">{keep}{change}<div class="m-line" style="left:{w(threshold)}"></div></div>')


def tower(steps, base, p, threshold, who):
    """SHAP for someone who has never heard of it: a chance meter that starts at the typical car and grows or shrinks
    one input at a time, each row a plain sentence ("Starting around 14th lowered the chance from 12.5% to 3.7%").
    steps: [(name, value text, sentence subject, change in probability)] in the order to show"""
    t, cums, run = THEME, [base], base
    for *_, d in steps:
        run += d
        cums.append(run)
    top = min(1.0, max(0.1, -(-max(*cums, threshold, p) * 1.12 // 0.1) * 0.1))      # round up to the next 10%
    legend = ('<div class="m-legend"><span><i class="k-fill"></i>chance so far</span>'
              '<span><i class="k-add"></i>added by this input</span><span><i class="k-lost"></i>taken away by this '
              f'input</span><span><i class="k-line"></i>podium line ({threshold:.1%}): the model says "podium" once the '
              f'bar reaches it</span></div>')
    rows = [f'<div class="s-row start"><div class="s-icon">◷</div><div class="s-text"><b>A typical car</b> on the grid '
            f'has a <b>{base:.1%}</b> chance of a podium ({odds(base)}). That is where the model starts.</div>'
            f'{_meter(0, base, top, threshold, "rgba(243,243,245,0.35)")}<div class="s-after">{base:.1%}</div></div>']
    for (name, val, subject, d), a, b in zip(steps, cums, cums[1:]):
        pts = round(100 * d, 1)
        if pts > 0:
            icon, verb, cls = '<span class="arrow-up">▲</span>', f"raised the chance from {a:.1%} to <b>{b:.1%}</b>", "up"
        elif pts < 0:
            icon, verb, cls = '<span class="arrow-down">▼</span>', f"lowered the chance from {a:.1%} to <b>{b:.1%}</b>", "down"
        else:
            icon, verb, cls = '<span class="s-zero">•</span>', "made almost no difference", "zero"
        tag = "" if cls == "zero" else f'<span class="s-tag {cls}">{size_word(pts)}: {pts:+.1f} points</span>'
        rows.append(f'<div class="s-row"><div class="s-icon">{icon}</div><div class="s-text"><span class="s-name">'
                    f'{html.escape(name)}</span> {tag}<br>{html.escape(subject[:1].upper() + subject[1:])} {verb}.</div>'
                    f'{_meter(a, b, top, threshold)}<div class="s-after">{b:.1%}</div></div>')
    call = ("reaches the podium line, so the model says <b>podium</b>" if p >= threshold
            else "stays below the podium line, so the model says <b>no podium</b>")
    rows.append(f'<div class="s-row end"><div class="s-icon">🏁</div><div class="s-text"><b>Final chance for '
                f'{html.escape(who)}: {p:.1%}</b> ({odds(p)}). It {call}.</div>'
                f'{_meter(0, p, top, threshold, t["up"] if p >= threshold else "rgba(243,243,245,0.55)")}'
                f'<div class="s-after">{p:.1%}</div></div>')
    head = ('<div class="s-row s-head"><div></div><div>What the model looked at, one thing at a time</div>'
            f'<div>Chance meter (0 to {top:.0%})</div><div class="s-after">Chance after</div></div>')
    st.markdown(legend + '<div class="tower" role="table" aria-label="How each input moved the podium chance">'
                + head + "".join(rows) + "</div>", unsafe_allow_html=True)


def lime_rules(items):
    """LIME as plain rules: [(rule in words, what this car has, weight)], biggest first. The weight has no unit, so
    it is shown only as a strength compared with the strongest rule, in words a reader can say out loud"""
    big = max((abs(w) for _, _, w in items), default=0) or 1
    rows = []
    for rule, have, w in items:
        share = abs(w) / big
        how = "much" if share >= 0.5 else "" if share >= 0.2 else "slightly"
        up = w > 0
        col = THEME["up"] if up else THEME["down"]
        effect = (f"a podium is {how} more likely" if up else f"a podium is {how} less likely").replace("  ", " ")
        icon = '<span class="arrow-up">▲</span>' if up else '<span class="arrow-down">▼</span>'
        rows.append(f'<div class="rule"><div class="what">{icon} <b>{html.escape(rule[:1].upper() + rule[1:])}</b> → '
                    f'{effect}<small>This car: {html.escape(have)} · LIME weight {w:+.3f}</small></div>'
                    f'<div class="meter"><i style="width:{share:.0%};background:{col}"></i></div>'
                    f'<div class="lean">{"strongest rule" if share >= 0.999 else f"{share:.0%} as strong"}</div></div>')
    st.markdown('<div class="tower">' + "".join(rows) + "</div>", unsafe_allow_html=True)


def callout(text, ok=True, where=st):
    where.markdown(f'<div class="callout {"ok" if ok else "miss"}">{text}</div>', unsafe_allow_html=True)


def answer_card(slot, model, text, context, meta_text="", where=st):
    """one model's answer: slot (A / B), short model name, the answer with every number checked against the context
    the model was given (the evaluation's numbers_ok check): solid underline = in the retrieved rows, dashed orange =
    not in them; a one-line summary of that check under the answer"""
    from compare_models import canon, numbers                     # the evaluation's own number rules
    ctx = numbers(context) if context else set()
    esc = html.escape(text or "", quote=False)          # no &#x27;: its digits would be read as a number

    def mark(m):
        start = m.start()
        line_start = esc.rfind("\n", 0, start) + 1
        if not esc[line_start:start].strip() and re.match(r"\d+[.)]\s", esc[start:]):    # a list marker "1. "
            return m.group(0)
        n = m.group(0).rstrip(".,:")
        rest = m.group(0)[len(n):]
        ok = canon(n) in ctx
        title = "in the retrieved rows" if ok else "not in the retrieved rows"
        return f'<span class="{"n-ok" if ok else "n-bad"}" title="{title}">{n}</span>{rest}'
    body = re.sub(r"\d+(?:[.,:]\d+)*", mark, esc) if context else esc
    said = numbers(text or "")
    bad = sorted(said - ctx)
    if not context:
        check = ""
    elif not said:
        check = '<div class="check">No numbers in this answer to check.</div>'
    elif not bad:
        check = (f'<div class="check">✓ <b>All {len(said)} number{"s" if len(said) > 1 else ""}</b> in this answer '
                 f'are in the rows retrieved from the graph (underlined).</div>')
    else:
        check = (f'<div class="check" style="color:#F4A57C">! <b>{len(bad)} of {len(said)}</b> numbers are not in the '
                 f'retrieved rows: {html.escape(", ".join(bad))} (dashed). Check them before trusting them.</div>')
    short = model                                        # the full model id (brief 5.2: each answer is labelled with it)
    where.markdown(f'<div class="ans-head"><span class="slot {"b" if slot == "B" else ""}">{slot}</span>'
                   f'<span class="mname">{html.escape(short)}</span><span class="meta">{html.escape(meta_text)}</span>'
                   f'</div>', unsafe_allow_html=True)
    where.markdown(body, unsafe_allow_html=True)        # markdown kept (a model may answer with a list)
    if check:
        where.markdown(check, unsafe_allow_html=True)


def board(row, where=st):
    """a one-row result as timing-board tiles: the label small, the value big; 291.0 -> 291"""
    def fmt(v):
        if isinstance(v, float) and v.is_integer():
            return f"{int(v):,}"
        if isinstance(v, float):
            return f"{v:,.3f}".rstrip("0").rstrip(".")
        if isinstance(v, int) and not isinstance(v, bool):
            return f"{v:,}" if abs(v) >= 10000 else str(v)
        return str(v)
    tiles = []
    for k, v in row.items():                             # every field, as the old field / value table had
        v = "—" if v is None else ", ".join(map(str, v)) if isinstance(v, list) else str(v) if isinstance(v, dict) else v
        text = not isinstance(v, (int, float)) or isinstance(v, bool)
        tiles.append(f'<div class="tile{" text" if text else ""}"><span>{html.escape(k.replace("_", " "))}</span>'
                     f'<b>{html.escape(fmt(v))}</b></div>')
    where.markdown('<div class="board">' + "".join(tiles) + "</div>", unsafe_allow_html=True)


NOUN = {"Result": ("race result", "race results"), "Race": ("race", "races"), "Season": ("season", "seasons"),
        "Constructor": ("team", "teams"), "Driver": ("driver", "drivers"), "Circuit": ("circuit", "circuits"),
        "Qualifying": ("qualifying result", "qualifying results"), "PitStop": ("pit stop", "pit stops"),
        "Status": ("finishing status", "finishing statuses")}
LINK = {"FOR_RACE": "belongs to its race", "BY_DRIVER": "points to its driver", "FOR_CONSTRUCTOR": "points to its team",
        "AT_CIRCUIT": "is held at its circuit", "IN_SEASON": "is part of its season",
        "HAS_STATUS": "ends with a finishing status"}


def noun(label, n=1):
    one, many = NOUN.get(label, (label.lower(), label.lower() + "s"))
    return one if n == 1 else many


def graph_story(g, full=False):
    """the graph in plain words: what it is made of, what the rings mean, and one sentence per kind of link"""
    from collections import Counter
    counts = Counter(n["label"] for n in g["nodes"])
    parts = [f"{c} {noun(lab, c)}" for lab, c in counts.most_common()]
    things = ", ".join(parts[:-1]) + (" and " if len(parts) > 1 else "") + parts[-1]
    hits = sum(bool(n.get("answer")) for n in g["nodes"])
    what = ("everything the database search looked at, not only what the answer needed" if full
            else "only the part of the knowledge graph the answer is built on")
    more = (f" The full search touched {g['total']} things; the {len(g['nodes'])} most relevant are shown."
            if g["total"] > len(g["nodes"]) else "")
    head = (f"This picture shows {what}: <b>{things}</b>, joined by <b>{len(g['edges'])} links</b>.{more} "
            + ((f"The <b>bigger, ringed circle</b> holds a name, year or number that appears in the answer."
                if hits == 1 else
                f"The <b>{hits} bigger, ringed circles</b> hold a name, year or number that appears in the answer.")
               if hits else ""))
    links = []
    for st_, c in sorted(g["statements"].items(), key=lambda x: -x[1]):
        m = re.match(r"\((\w+)\)-\[:(\w+)\]->\((\w+)\)", st_)
        if m:
            a, rel, b = m.groups()
            phrase = LINK.get(rel, f"is linked ({rel}) to its {noun(b)}")
            links.append(f"<li>Each <b>{noun(a)}</b> {phrase} <span class='muted'>({c} link{'s' if c != 1 else ''})"
                         f"</span></li>")
    return head, links


FINISH = {"R": "retired", "D": "was disqualified", "N": "was not classified", "W": "withdrew", "F": "failed to qualify",
          "E": "was excluded"}
SIZE = {"Driver": 48, "Constructor": 48, "Circuit": 40, "Season": 40, "Race": 34, "Result": 20, "Qualifying": 20,
        "PitStop": 20, "Status": 22}      # the people and teams large, one-race records small


def short_race(name):
    return name.replace(" Grand Prix", " GP")


def links(g):
    """node id -> {relationship: [neighbour node]} (outgoing), and the node by id"""
    by_id = {n["id"]: n for n in g["nodes"]}
    out = {}
    for e in g["edges"]:
        if e["_s"] in by_id and e["_e"] in by_id:
            out.setdefault(e["_s"], {}).setdefault(e["relationship"], []).append(by_id[e["_e"]])
    return out, by_id


def _first(out, nid, rel):
    return (out.get(nid, {}).get(rel) or [None])[0]


def _surname(d):
    return (d["name"] or "").split(" ")[-1] if d else ""


def captions(g):
    """node id -> a caption a fan can read: "Leclerc · P3" for a result, "Australian GP 2019" for a race"""
    out, by_id = links(g)
    cap = {}
    for nid, n in by_id.items():
        d, lab = n.get("detail", {}), n["label"]
        who = _surname(_first(out, nid, "BY_DRIVER"))
        if lab == "Result":
            pt = d.get("positionText", n["name"])
            place = f"P{pt}" if str(pt).isdigit() else {"R": "DNF", "D": "DSQ", "W": "DNS"}.get(pt, pt)
            cap[nid] = f"{who} · {place}" if who else place
        elif lab == "Qualifying":
            cap[nid] = f"{who} · Q{d.get('position', '?')}" if who else f"Q{d.get('position', '?')}"
        elif lab == "PitStop":
            cap[nid] = f"{who} · stop {d.get('stop', '?')}" + (f" · {d['duration']}s" if d.get("duration") else "")
        elif lab == "Race":
            cap[nid] = short_race(n["name"] or n["key"])
        else:
            cap[nid] = n["name"] or n["key"] or lab
    return cap


def sentences(g):
    """the graph written out: one sentence per race result, qualifying result or pit stop, then the races, then any
    other link. -> [(group, sentence)]"""
    out, by_id = links(g)
    said, rows = set(), []
    for nid, n in by_id.items():
        lab, d = n["label"], n.get("detail", {})
        drv, team = _first(out, nid, "BY_DRIVER"), _first(out, nid, "FOR_CONSTRUCTOR")
        race, status = _first(out, nid, "FOR_RACE"), _first(out, nid, "HAS_STATUS")
        who = drv["name"] if drv else "A driver"
        at = f" at the {race['name']}" if race else ""
        for_ = f" for {team['name']}" if team else ""
        if lab == "Result":
            pt = d.get("positionText", n["name"])
            done = (f"finished {ordinal_word(pt)}" if str(pt).isdigit() else FINISH.get(pt, f"ended '{pt}'"))
            extra = []
            if d.get("grid") not in (None, "0"):
                extra.append(f"from {ordinal_word(d['grid'])} on the grid")
            if d.get("points") not in (None, "0.0", "0"):
                extra.append(f"{float(d['points']):g} points")
            if status and status["name"] not in ("Finished",) and str(pt).isdigit():
                extra.append(f"status: {status['name']}")
            rows.append((race["name"] if race else "", f"{who} {done}{for_}{at}"
                         + (f" ({', '.join(extra)})" if extra else "") + "."))
        elif lab == "Qualifying":
            rows.append((race["name"] if race else "",
                         f"{who} qualified {ordinal_word(d.get('position', '?'))}{for_}{at}."))
        elif lab == "PitStop":
            rows.append((race["name"] if race else "",
                         f"{who} made pit stop {d.get('stop', '?')} on lap {d.get('lap', '?')}{at}"
                         + (f", stationary for {d['duration']} s" if d.get("duration") else "") + "."))
        else:
            continue
        said |= {e for e in (nid,)}
    for nid, n in by_id.items():
        if n["label"] == "Race":
            season, circuit = _first(out, nid, "IN_SEASON"), _first(out, nid, "AT_CIRCUIT")
            parts = ([f"was held at {circuit['name']}"] if circuit else []) + \
                    ([f"is part of the {season['name']} season"] if season else [])
            if parts:
                rows.append(("", f"The {n['name']} " + " and ".join(parts) + "."))
    return sorted(rows, key=lambda r: (r[0] == "", r[0]))


def ordinal_word(x):
    try:
        n = int(float(x))
    except (TypeError, ValueError):
        return str(x)
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def written(g, limit=80, where=st):
    """the graph as text a person can read top to bottom"""
    head, kinds = graph_story(g)
    rows = sentences(g)
    shown = rows[:limit]
    items = "".join(f"<li>{html.escape(s)}</li>" for _, s in shown)
    more = (f'<p class="muted">… and {len(rows) - limit} more facts like these (see the tables).</p>'
            if len(rows) > limit else "")
    where.markdown(f'<div class="callout ok g-story">{head}<ul>{"".join(kinds)}</ul></div>'
                   f'<div class="written"><h4>What the graph says, fact by fact</h4><ol>{items}</ol>{more}</div>',
                   unsafe_allow_html=True)


def story(g, full=False, where=st):
    head, links = graph_story(g, full)
    where.markdown(f'<div class="callout ok g-story">{head}<ul>{"".join(links)}</ul></div>', unsafe_allow_html=True)


def waterfall(steps, base, p, threshold):
    """SHAP as a classic waterfall (analyst view): the base value, each input as a floating bar from the running total
    before it to the one after it, then the prediction. Percent on the x axis; the podium threshold is in the title"""
    rows, run = [{"step": "base value", "start": 0.0, "end": 100 * base, "kind": "base"}], base
    for name, d in steps:
        rows.append({"step": name, "start": 100 * run, "end": 100 * (run + d), "kind": "up" if d > 0 else "down"})
        run += d
    rows.append({"step": "prediction", "start": 0.0, "end": 100 * p, "kind": "total"})
    df = pd.DataFrame(rows)
    df["label"] = [f"{r.end:.1f}%" if r.kind in ("base", "total") else f"{r.end - r.start:+.1f}" for r in df.itertuples()]
    df["tip"] = [f"{r.start:.1f}% → {r.end:.1f}%" for r in df.itertuples()]
    t = THEME
    y = alt.Y("step:N", sort=list(df["step"]), title=None,
              axis=alt.Axis(labelColor=t["muted"], labelFontSize=12, labelLimit=240, ticks=False, domain=False))
    top = max(df[["start", "end"]].max().max(), 100 * threshold) * 1.15
    x = alt.X("start:Q", title="podium probability (%)", scale=alt.Scale(domain=[0, top]),
              axis=alt.Axis(labelColor=t["muted"], titleColor=t["muted"], gridColor="#2C2C3A"))
    base_chart = alt.Chart(df)
    bar = base_chart.mark_bar(height=16, cornerRadius=2).encode(
        y=y, x=x, x2="end:Q", tooltip=[alt.Tooltip("step:N"), alt.Tooltip("tip:N", title="running total"),
                                       alt.Tooltip("label:N", title="change")],
        color=alt.Color("kind:N", legend=None, scale=alt.Scale(domain=["base", "up", "down", "total"],
                                                                range=[t["faint"], t["up"], t["down"], t["text"]])))
    text = base_chart.mark_text(align="left", dx=6, fontSize=12, color=t["text"]).encode(
        y=y, x=alt.X("max_end:Q", scale=alt.Scale(domain=[0, top])), text="label:N").transform_calculate(
        max_end="max(datum.start, datum.end)")
    return (bar + text).properties(height=34 * len(df) + 20, title=alt.TitleParams(
        f"SHAP waterfall: base {100 * base:.1f}% → prediction {100 * p:.1f}% (podium threshold {100 * threshold:.1f}%)",
        anchor="start", fontSize=14, fontWeight=600, color=t["text"], offset=12)
    ).configure_view(strokeWidth=0).configure(background="transparent")


def bars(vals, title, decimals, unit=""):
    """signed horizontal bars, largest first: blue = pushed the estimate up, orange = down. Thin bars from a shared
    zero, values in the text colour beside each bar, a tooltip per bar, the finding in the title. Altair: it
    follows the app's theme and stays crisp at any width"""
    t = THEME
    df = pd.DataFrame({"input": list(vals), "value": list(vals.values())})
    df["effect"] = df["value"].map(lambda x: "raised the estimate" if x > 0 else "lowered the estimate")
    df["shown"] = df["value"].map(lambda x: f"{x:+.{decimals}f}")              # the unit is in the title
    df["tip"] = df["shown"] + (f" {unit}" if unit else "")
    order = list(df["input"])
    big = max(df["value"].abs().max(), 1e-9)                    # room for the labels beside the longest bars
    lo, hi = min(df["value"].min(), 0) * 1.35 - big * 0.12, max(df["value"].max(), 0) * 1.35 + big * 0.12
    y = alt.Y("input:N", sort=order, title=None,
              axis=alt.Axis(labelColor=t["muted"], labelFontSize=13, labelLimit=220, ticks=False, domain=False))
    x = alt.X("value:Q", title=None, axis=None, scale=alt.Scale(domain=[lo, hi]))
    tip = [alt.Tooltip("input:N", title="input"), alt.Tooltip("tip:N", title="contribution"),
           alt.Tooltip("effect:N", title="effect")]
    base = alt.Chart(df)
    bar = base.mark_bar(height=16, cornerRadiusEnd=3).encode(
        y=y, x=x, tooltip=tip,
        color=alt.Color("effect:N", legend=None,
                        scale=alt.Scale(domain=["raised the estimate", "lowered the estimate"],
                                        range=[t["up"], t["down"]])))
    label = dict(fontSize=13, color=t["text"])
    pos = (base.transform_filter("datum.value > 0").mark_text(align="left", dx=6, **label)
           .encode(y=y, x=x, text="shown:N"))
    neg = (base.transform_filter("datum.value <= 0").mark_text(align="right", dx=-6, **label)
           .encode(y=y, x=x, text="shown:N"))
    # no separate zero-rule layer: with one, Streamlit 1.68 draws nothing
    chart = (bar + pos + neg).properties(
        height=max(34 * len(df) + 10, 90),
        title=alt.TitleParams(title, anchor="start", fontSize=14, fontWeight=600, color=t["text"], offset=12))
    return chart.configure_view(strokeWidth=0).configure(background="transparent")


ANSWER = " (answer)"          # a node that holds a value of the answer rows: same colour and icon, larger, white ring


def legend(g, where=st):
    """the node types in this drawing: colour, icon name, count; and what the larger ringed nodes mean"""
    from collections import Counter
    counts = Counter(n["label"] for n in g["nodes"])
    hits = sum(bool(n.get("answer")) for n in g["nodes"])
    items = "".join(f'<span><i style="background:{NODE_STYLE.get(lab, ("#8A8A99",))[0]}"></i>{html.escape(lab)} '
                    f'<b>{c}</b></span>' for lab, c in counts.most_common())
    ring = (f'<span><i class="ring"></i>holds a value from the answer <b>{hits}</b></span>' if hits else "")
    where.markdown(f'<div class="g-legend">{items}{ring}</div>', unsafe_allow_html=True)


def graph(g, key, height=GRAPH_H):
    """the retrieved graph, drawn to be read: Cytoscape.js, one colour and icon per kind of node, captions a fan can
    read ("Leclerc · P3", "Australian GP 2019"), drivers and teams drawn large and one-race records small, answer
    nodes ringed; every arrow carries its relationship name (on graphs over 80 nodes, once zoomed in). Click a node
    for its details.
    streamlit-cytoscape when installed, else st-link-analysis, else pyvis"""
    tag = lambda n: n["label"] + (ANSWER if n.get("answer") else "")          # noqa: E731
    cap = captions(g)
    nodes = [{"data": {"id": n["id"], "label": tag(n), "name": cap.get(n["id"]) or n["name"] or n["label"],
                       "key": n["key"], **{k: v for k, v in n.get("detail", {}).items()}}} for n in g["nodes"]]
    edges = [{"data": {"id": f"e{i}", "label": e["relationship"], "source": e["_s"], "target": e["_e"]}}
             for i, e in enumerate(g["edges"])]
    used = sorted({tag(n) for n in g["nodes"]})
    rels = sorted({e["relationship"] for e in g["edges"]})
    big = len(g["nodes"]) > 80
    layout = {"name": "fcose", "animate": "end", "padding": 30, "nodeRepulsion": 6000 if big else 12000,
              "idealEdgeLength": 55 if big else 85, "nodeSeparation": 60, "quality": "proof"}
    style = lambda lab: NODE_STYLE.get(lab.replace(ANSWER, ""), ("#8A8A99", "description"))      # noqa: E731
    try:
        from streamlit_cytoscape import EdgeStyle, NodeStyle, streamlit_cytoscape
        t = THEME

        def css(lab):
            base_lab, hit = lab.replace(ANSWER, ""), lab.endswith(ANSWER)
            size = SIZE.get(base_lab, 28) * (0.75 if big else 1) + (8 if hit else 0)
            small = size < 30
            return {"width": size, "height": size, "font-size": 9 if small else 11, "font-weight": 700 if hit else 400,
                    "text-margin-y": 3, "color": t["text"] if not small or hit else t["muted"],
                    "min-zoomed-font-size": 0 if (hit or not small) and not big else 9,
                    "text-wrap": "ellipsis", "text-max-width": 140, "text-outline-color": t["bg"],
                    "text-outline-width": 2, "border-width": 3 if hit else 0, "border-color": t["text"]}
        edge_css = {"min-zoomed-font-size": 9 if big else 0, "font-size": 7, "font-weight": 600,
                    "color": "#B8B8C6", "text-rotation": "autorotate", "text-background-color": t["bg"],
                    "text-background-opacity": 0.9, "text-background-padding": 1, "text-background-shape": "roundrectangle",
                    "line-color": "#3A3A4A", "target-arrow-color": "#55556A", "width": 1.2, "arrow-scale": 0.7,
                    "curve-style": "bezier"}
        styles = [NodeStyle(lab, style(lab)[0], "name", style(lab)[1], custom_styles=css(lab)) for lab in used]
        edge_styles = [EdgeStyle(r, caption="label", directed=True, custom_styles=edge_css) for r in rels]
        streamlit_cytoscape({"nodes": nodes, "edges": edges}, layout, styles, edge_styles, height=height, key=key)
        return
    except ImportError:
        pass
    try:
        from st_link_analysis import EdgeStyle, NodeStyle, st_link_analysis
    except ImportError:
        return _pyvis(g)
    styles = [NodeStyle(lab, style(lab)[0], "name", ICON_LINK.get(lab.replace(ANSWER, ""), style(lab)[1]))
              for lab in used]
    edge_styles = [EdgeStyle(r, "#6B6B7B", caption="label", directed=True) for r in rels]
    st_link_analysis({"nodes": nodes, "edges": edges}, layout, styles, edge_styles, height=height, key=key)


def _pyvis(g):
    from pyvis.network import Network
    net = Network(height="420px", width="100%", directed=True, cdn_resources="in_line", bgcolor=THEME["bg"],
                  font_color=THEME["text"])
    for x in g["nodes"]:
        net.add_node(x["id"], label=x["name"] or x["label"], title=f"{x['label']} {x['key']}",
                     color=NODE_STYLE.get(x["label"], ("#8A8A99",))[0])
    for e in g["edges"]:
        net.add_edge(e["_s"], e["_e"], label=e["relationship"], color=THEME["faint"])
    st.iframe(net.generate_html(), height=440)
