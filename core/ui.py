"""Shared look and small building blocks used by every page."""
import base64
import functools

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from . import universe as U
from .config import ASSETS, DARK, LIGHT

STEPS = ["Markets", "Banks", "Forecast", "Econometrics", "Risk", "Portfolio", "Trading", "ML drivers",
         "Recommendation", "Report"]


def theme():
    try:
        return LIGHT if st.context.theme.type == "light" else DARK
    except Exception:
        return DARK


def is_dark():
    return theme() is DARK


@functools.lru_cache
def b64(name):
    return base64.b64encode((ASSETS / name).read_bytes()).decode()


def css():
    t = theme()
    st.html(f"""<style>
.block-container {{padding-top:4.2rem; padding-bottom:4rem; max-width:1480px;}}
h1 {{font-size:1.75rem !important; letter-spacing:-.01em; padding-bottom:.1rem !important;}}
h2 {{font-size:1.28rem !important;}} h3 {{font-size:1.06rem !important;}}
[data-testid="stMetric"] {{background:{t['panel']}; border:1px solid {t['line']}; border-radius:8px; padding:.7rem .9rem;}}
[data-testid="stMetricLabel"] p {{color:{t['muted']}; font-size:.8rem;}}
[data-testid="stMetricValue"] {{font-size:1.18rem; font-variant-numeric:tabular-nums; font-weight:650;}}
[data-testid="stMetricDelta"] {{font-size:.8rem;}}
[data-testid="stDataFrame"] {{font-variant-numeric:tabular-nums;}}
.bs-steps {{display:flex; flex-wrap:wrap; gap:4px; margin:.1rem 0 .7rem;}}
.bs-steps span {{font-size:.74rem; padding:3px 9px; border-radius:4px; color:{t['muted']}; background:{t['raised']}; white-space:nowrap;}}
.bs-steps span.done {{color:{t['text']};}}
.bs-steps span.on {{background:{t['gold']}; color:{'#0A1220' if t is DARK else '#FFFFFF'}; font-weight:700;}}
.bs-link {{color:{t['muted']}; font-size:.9rem; margin:0 0 .4rem; max-width:120ch;}}
.bs-link b {{color:{t['text']}; font-weight:650;}}
.bs-note {{background:{t['raised']}; border-radius:8px; padding:.75rem 1rem; margin:.4rem 0 .8rem; font-size:.93rem; line-height:1.55; max-width:95ch;}}
.bs-note b {{color:{t['gold']};}}
.bs-price {{font-size:1.9rem; font-weight:700; font-variant-numeric:tabular-nums; line-height:1.15;}}
.bs-sub {{color:{t['muted']}; font-size:.84rem;}}
.bs-up {{color:{t['up']};}} .bs-down {{color:{t['down']};}}
.bs-tag {{display:inline-block; padding:5px 14px; border-radius:5px; font-weight:700; font-size:1.02rem; border:1.5px solid;}}
.bs-plate {{background:#FFFFFF; border-radius:10px; padding:10px 14px; display:inline-block;}}
.bs-hero {{display:flex; align-items:center; justify-content:space-between; gap:2rem; flex-wrap:wrap; padding:1.2rem 0 .4rem;}}
.bs-hero p {{max-width:62ch; font-size:1.05rem; line-height:1.6; margin:.9rem 0 0; color:{t['text']};}}
.bs-flow {{display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:10px; margin:.5rem 0 1rem;}}
.bs-flow div {{background:{t['panel']}; border:1px solid {t['line']}; border-radius:8px; padding:.8rem .95rem; font-size:.87rem; line-height:1.5; color:{t['muted']};}}
.bs-flow strong {{display:block; color:{t['text']}; font-size:.97rem; margin-bottom:.2rem;}}
.bs-flow em {{color:{t['gold']}; font-style:normal; font-weight:700; margin-right:.4rem;}}
.bs-tw {{overflow-x:auto; border:1px solid {t['line']}; border-radius:8px; margin:.2rem 0 1rem;}}
.bs-t {{width:100%; border-collapse:collapse; font-size:.88rem; line-height:1.5; font-variant-numeric:tabular-nums;}}
.bs-t th {{text-align:left; background:{t['raised']}; color:{t['muted']}; font-weight:600; padding:.55rem .8rem;}}
.bs-t td {{padding:.6rem .8rem; border-top:1px solid {t['line']}; vertical-align:top; min-width:84px;}}
.bs-t td:last-child {{min-width:200px;}}
.bs-t td:first-child {{font-weight:650; white-space:nowrap;}}
.bs-members {{display:flex; flex-wrap:wrap; gap:8px;}}
.bs-members span {{background:{t['panel']}; border:1px solid {t['line']}; border-radius:6px; padding:.4rem .75rem; font-size:.92rem;}}
.bs-members i {{color:{t['muted']}; font-style:normal; font-size:.8rem; margin-left:.4rem;}}
div[data-testid="stDialog"] [role="dialog"] {{border:1px solid {t['line']};}}
div[data-testid="stDialog"] [data-testid="stHeading"] h2 {{font-size:1.1rem !important;}}
button[kind="primary"] p {{font-weight:700;}}
{'button[kind="primary"], button[kind="primary"] p, button[kind="primary"] span, [data-testid="stMultiSelectTagsContainer"] [data-tag], [data-testid="stMultiSelectTagsContainer"] [data-tag] * {color:#0A1220 !important;}' if t is DARK else ''}
iframe {{border-radius:8px;}}
@media (prefers-reduced-motion: no-preference) {{
  div[data-testid="stDialog"] [role="dialog"] {{animation:bsin .18s ease-out;}}
  @keyframes bsin {{from {{opacity:0; transform:translateY(8px);}} to {{opacity:1; transform:none;}}}}
}}
@media (max-width:640px) {{ .block-container {{padding-left:.9rem; padding-right:.9rem;}} .bs-price {{font-size:1.5rem;}} }}
</style>""")


# ---------- Widgets that remember their value when the user changes page ----------
def _key(key, options, default):
    k = "k_" + key
    if k not in st.session_state or (options is not None and st.session_state[k] not in options):
        st.session_state[k] = default if options is None or default in options else options[0]
    return k


def pick(label, options, default, key, **kw):
    options = list(options)
    return st.segmented_control(label, options, key=_key(key, options, default), required=True, **kw)


def select(label, options, default, key, **kw):
    options = list(options)
    return st.selectbox(label, options, key=_key(key, options, default), **kw)


def slide(label, lo, hi, default, key, step=None, **kw):
    k = _key(key, None, default)
    st.session_state[k] = min(max(st.session_state[k], lo), hi)
    return st.slider(label, lo, hi, step=step, key=k, **kw)


def number(label, lo, hi, default, key, step=None, **kw):
    k = _key(key, None, default)
    st.session_state[k] = min(max(st.session_state[k], lo), hi)
    return st.number_input(label, lo, hi, step=step, key=k, **kw)


def switch(label, default, key, **kw):
    return st.toggle(label, key=_key(key, None, default), **kw)


# ---------- Page furniture ----------
def page(title, step=None, takes="", gives=""):
    st.title(title)
    if step:
        i = STEPS.index(step)
        st.html('<div class="bs-steps">' + "".join(
            f'<span class="{"on" if j == i else "done" if j < i else ""}">{s}</span>' for j, s in enumerate(STEPS)) + "</div>")
    bits = [f"<b>{a}</b> {b}" for a, b in (("Uses:", takes), ("Passes on:", gives)) if b]
    if bits:
        st.html(f'<p class="bs-link">{" &nbsp; ".join(bits)}</p>')


def next_step(name, label=None):
    p = st.session_state.get("_pages", {}).get(name)
    if p is not None:
        st.divider()
        if st.button(label or f"Next: {name}", type="primary", icon=":material/arrow_forward:", icon_position="right",
                     key=f"next_{name}"):
            st.switch_page(p)


def note(html):
    """Plain-language reading of the result above it."""
    st.html(f'<div class="bs-note">{html}</div>')


def day(x):
    """2026-12-18 becomes 18 Dec 2026."""
    try:
        d = pd.Timestamp(x)
        return f"{d.day} {d:%b %Y}"
    except (ValueError, TypeError):
        return ""


def unit(a):
    return f"Price, {a.unit}" if a.unit else "Price"


def fmt(x, kind="pct", d=1):
    if x is None or not np.isfinite(x):
        return "n/a"
    if kind == "pct":
        return f"{x * 100:,.{d}f}%"
    if kind == "inr":
        return f"₹{inr(x, d)}"
    return f"{x:,.{d}f}"


def inr(x, d=0):
    """Indian digit grouping."""
    neg, x = x < 0, abs(x)
    s = f"{x:.{d}f}"
    whole, _, dec = s.partition(".")
    if len(whole) > 3:
        head, tail = whole[:-3], whole[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        whole = ",".join(([head] if head else []) + parts + [tail])
    return ("-" if neg else "") + whole + (f".{dec}" if dec else "")


def price(x, a):
    if x is None or not np.isfinite(x):
        return "n/a"
    d = 0 if x >= 10000 else (2 if x >= 1 else 4)
    return f"₹{inr(x, d)}" if a.unit.startswith("₹") else inr(x, d)


def metrics(items, per_row=6):
    """items: list of (label, value, delta or None, help or None)."""
    for i in range(0, len(items), per_row):
        row = items[i:i + per_row]
        for c, it in zip(st.columns(per_row if len(items) > per_row else len(row)), row):
            it = (*it, None, None)[:4]
            lower = it[2] and "NPA" in it[0]
            c.metric(it[0], it[1], it[2], help=it[3], delta_color="inverse" if lower else "normal")


def table(df, pct=(), num=None, height=None, hide=True, key=None, **cfg):
    """Data table with consistent number formats. pct columns hold fractions."""
    d = df.copy()
    cc = {}
    for c in d.columns:
        if c in pct:
            d[c] = pd.to_numeric(d[c], errors="coerce") * 100
            cc[c] = st.column_config.NumberColumn(c, format="%.1f%%")
        elif pd.api.types.is_float_dtype(d[c]):
            cc[c] = st.column_config.NumberColumn(c, format=f"%.{(num or {}).get(c, 3)}f")
    cc.update(cfg)
    kw = {"height": height if height is not None else ("content" if len(d) <= 14 else "auto")}
    st.dataframe(d, hide_index=hide, column_config=cc, key=key, **kw)


def text_table(head, rows):
    """Table for longer text: wraps instead of cutting off."""
    esc = lambda x: str(x).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    st.html('<div class="bs-tw"><table class="bs-t"><thead><tr>' + "".join(f"<th>{esc(h)}</th>" for h in head) + "</tr></thead><tbody>" +
            "".join("<tr>" + "".join(f"<td>{esc(c)}</td>" for c in r) + "</tr>" for r in rows) + "</tbody></table></div>")


def busy(text):
    return st.spinner(text, show_time=False)


# ---------- Charts ----------
def colors(symbols):
    """Colour belongs to the asset, based on its place in the chosen set, so filters never repaint it."""
    t = theme()
    order = list(dict.fromkeys(list(st.session_state.get("basket", [])) + list(symbols)))
    return {s: t["series"][order.index(s)] if order.index(s) < len(t["series"]) else t["other"] for s in symbols}


def layout(fig, h=380, legend=True, y=None, x=None, pct=False):
    t = theme()
    fig.update_layout(
        height=h, margin=dict(l=8, r=12, t=26, b=8), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=t["panel"],
        font=dict(family="Manrope, sans-serif", size=12.5, color=t["muted"]), hovermode="x unified",
        hoverlabel=dict(bgcolor=t["raised"], bordercolor=t["line"], font=dict(color=t["text"], family="Manrope, sans-serif")),
        showlegend=legend, legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0, font=dict(color=t["text"])),
        colorway=t["series"], bargap=.3, barcornerradius=4)
    ax = dict(gridcolor=t["line"], gridwidth=1, zerolinecolor=t["other"], zerolinewidth=1, linecolor=t["line"],
              title_font=dict(size=12), automargin=True)
    fig.update_xaxes(**{**ax, "showgrid": False}, title_text=x)
    fig.update_yaxes(**ax, title_text=y, tickformat=".0%" if pct else None)
    return fig


def show(fig, key=None, **kw):
    st.plotly_chart(fig, theme=None, key=key, config={"displaylogo": False, "scrollZoom": False, "modeBarButtonsToRemove": [
        "lasso2d", "select2d", "autoScale2d"]}, **kw)


def lines(df, names=None, h=380, y=None, pct=False, cols=None, dash=None, key=None, width=2):
    fig = go.Figure()
    cols = cols or colors(list(df.columns))
    for i, c in enumerate(df.columns):
        fig.add_scatter(x=df.index, y=df[c], name=(names or {}).get(c, c), mode="lines",
                        line=dict(width=width, color=cols.get(c), dash=(dash or {}).get(c, "solid" if i < 7 else "dot")))
    show(layout(fig, h, len(df.columns) > 1, y, pct=pct), key)
    return fig


def bars(labels, values, h=320, y=None, pct=False, horizontal=False, signed=False, key=None, color=None, text=True):
    t = theme()
    v = np.asarray(values, float)
    col = [t["up"] if x >= 0 else t["down"] for x in v] if signed else (color or t["series"][1])
    lab = [f"{x:.1%}" if pct else f"{x:,.2f}" for x in v] if text else None
    f = go.Figure(go.Bar(x=v if horizontal else labels, y=labels if horizontal else v, orientation="h" if horizontal else "v",
                         marker_color=col, text=lab, textposition="outside", textfont=dict(color=t["text"]), cliponaxis=False))
    layout(f, h, False, None if horizontal else y, y if horizontal else None)
    f.update_layout(hovermode="closest")
    (f.update_xaxes if horizontal else f.update_yaxes)(tickformat=".0%" if pct else None, showgrid=True)
    if horizontal:
        f.update_yaxes(autorange="reversed", showgrid=False)
        lo, hi = min(v.min(), 0), max(v.max(), 0)
        f.update_xaxes(range=[lo - (hi - lo) * .14 if lo < 0 else 0, hi + (hi - lo) * .14 if hi > 0 else 0])
    show(f, key)


def heat(m, h=380, diverging=True, fmt_=".2f", zmid=0, zmin=None, zmax=None, key=None):
    t = theme()
    scale = [[0, t["down"]], [.5, t["mid"]], [1, t["up"]]] if diverging else [[i / 3, c] for i, c in enumerate(t["seq"])]
    f = go.Figure(go.Heatmap(z=m.to_numpy(float), x=list(m.columns), y=list(m.index), colorscale=scale, zmin=zmin, zmax=zmax,
                             zmid=zmid if diverging and zmin is None else None, texttemplate="%{z:" + fmt_ + "}", xgap=2, ygap=2,
                             textfont=dict(size=13), colorbar=dict(thickness=10, outlinewidth=0, tickfont=dict(color=t["muted"]))))
    layout(f, h, False)
    f.update_layout(hovermode="closest")
    f.update_xaxes(type="category")
    f.update_yaxes(type="category", autorange="reversed")
    show(f, key)


def verdict_tag(v):
    t = theme()
    c = {"Favourable": t["up"], "Unfavourable": t["down"]}.get(v, t["warn"])
    i = {"Favourable": "▲", "Unfavourable": "▼"}.get(v, "●")
    return f'<span class="bs-tag" style="color:{c};border-color:{c}">{i} {v}</span>'


def name_map(symbols):
    return {s: U.short(s) for s in symbols}


def skipped(missing, metas=None):
    if missing:
        st.warning("Left out for now, because there is not enough price data: " + ", ".join(U.short(s) for s in missing) +
                   ". Press **Refresh data** in the sidebar once you are online.", icon=":material/cloud_off:")
