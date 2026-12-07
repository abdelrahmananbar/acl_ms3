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


def graph(g, key):
    """the retrieved subgraph: Cytoscape.js with a colour, icon and always-visible caption per node label, labelled
    directed edges, click a node for its details. streamlit-cytoscape when installed (its per-label styles let the
    captions show at any zoom), else st-link-analysis (captions show once zoomed in), else pyvis"""
    nodes = [{"data": {"id": n["id"], "label": n["label"], "name": n["name"] or n["key"] or n["label"],
                       "key": n["key"]}} for n in g["nodes"]]
    edges = [{"data": {"id": f"e{i}", "label": e["relationship"], "source": e["_s"], "target": e["_e"]}}
             for i, e in enumerate(g["edges"])]
    used = sorted({n["label"] for n in g["nodes"]})
    rels = sorted({e["relationship"] for e in g["edges"]})
    layout = {"name": "fcose", "animate": "end", "padding": 30, "nodeRepulsion": 9000, "idealEdgeLength": 90}
    style = lambda lab: NODE_STYLE.get(lab, ("#8A8A99", "description"))      # noqa: E731
    try:
        from streamlit_cytoscape import EdgeStyle, NodeStyle, streamlit_cytoscape
        t = THEME
        node_css = {"min-zoomed-font-size": 0, "width": 30, "height": 30, "font-size": 10, "text-margin-y": 4,
                    "color": t["text"], "text-wrap": "ellipsis", "text-max-width": 130, "border-width": 0}
        edge_css = {"min-zoomed-font-size": 0, "font-size": 7, "color": t["muted"], "line-color": t["faint"],
                    "target-arrow-color": t["faint"], "text-background-color": t["bg"],
                    "text-background-opacity": 0.85, "arrow-scale": 0.8}
        styles = [NodeStyle(lab, style(lab)[0], "name", style(lab)[1], custom_styles=node_css) for lab in used]
        edge_styles = [EdgeStyle(r, caption="label", directed=True, custom_styles=edge_css) for r in rels]
        streamlit_cytoscape({"nodes": nodes, "edges": edges}, layout, styles, edge_styles, height=460, key=key)
        return
    except ImportError:
        pass
    try:
        from st_link_analysis import EdgeStyle, NodeStyle, st_link_analysis
    except ImportError:
        return _pyvis(g)
    styles = [NodeStyle(lab, style(lab)[0], "name", ICON_LINK.get(lab, style(lab)[1])) for lab in used]
    edge_styles = [EdgeStyle(r, "#6B6B7B", caption="label", directed=True) for r in rels]
    st_link_analysis({"nodes": nodes, "edges": edges}, layout, styles, edge_styles, height=460, key=key)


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
