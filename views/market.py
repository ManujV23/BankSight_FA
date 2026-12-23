"""Markets: the asset list, the pop-up window and the full-screen asset window."""
import pandas as pd
import streamlit as st

from core import data, tools, ui
from core import universe as U


def open_asset(symbol):
    st.session_state["_open"] = symbol


def _closed():
    st.session_state.pop("_open", None)


def _popup():
    """The window stays open until the user closes it, goes full screen or changes page."""
    s = st.session_state.get("_open")
    if s:
        # An invisible, changing suffix makes each window new to the browser, so it can always be reopened.
        @st.dialog(U.get(s).name + "\u200b" * (st.session_state.get("_nonce", 0) % 5 + 1), width="large", on_dismiss=_closed)
        def win():
            tools.render(s, "dlg")
        win()


def _quote_table(symbols, key):
    q = data.quotes(symbols)
    d = pd.DataFrame([{"Asset": U.get(s).name, "Price": ui.price(q[s][0], U.get(s)) if q[s][0] is not None else "Not loaded", "Change": f"{q[s][1]:+.2f}%" if q[s][1] is not None else "",
                       "Symbol": s.replace("MF:", "AMFI "), "Price date": ui.day(q[s][3]) if q[s][3] else "", "In your set": "Yes" if s in st.session_state.get("basket", []) else ""} for s in symbols])
    t = ui.theme()
    sty = d.style.map(lambda v: f"color:{t['up'] if v[0] == '+' else t['down']};font-weight:650" if v else "", subset=["Change"])
    n = st.session_state.setdefault("_nonce", 0)
    ev = st.dataframe(sty, hide_index=True, on_select="rerun", selection_mode=["single-row", "single-cell"], key=f"{key}_{n}", height="content", row_height=38,
                      column_config={"Asset": st.column_config.TextColumn(width="medium")})
    hit = ev.selection.rows or [c[0] for c in ev.selection.cells]
    if hit:
        st.session_state["_nonce"] = n + 1       # clears the row selection so the same asset can be opened again
        open_asset(symbols[hit[0]])
        st.rerun()
    return q


def show():
    ui.page("Markets", "Markets", gives="the assets you add, as clean daily returns.")
    c = st.columns([3, 1.3], vertical_alignment="bottom")
    with c[0]:
        text = st.text_input("Search any Indian share, index, fund or commodity", placeholder="For example SBI, gold or Tata Steel", key="mk_q", icon=":material/search:")
    with c[1]:
        auto = ui.switch("Refresh every minute", False, "mk_auto")
    if text:
        hits = data.search(text)
        if not hits:
            st.info("Nothing found. Try the company name or its NSE symbol.")
        for i, (s, label) in enumerate(hits[:8]):
            if st.button(label, key=f"hit_{i}_{s}", icon=":material/open_in_new:", type="tertiary"):
                open_asset(s)
    cls = ui.pick("Asset class", list(U.CLASSES), "Banks", "mk_cls", label_visibility="collapsed", wrap=True)
    if cls in U.CLASS_NOTES:
        st.caption(U.CLASS_NOTES[cls] + " **Click any row to open it.**")
    else:
        st.caption("**Click any row to open it.**")

    @st.fragment(run_every=60 if auto and "_open" not in st.session_state else None)
    def body():
        q = _quote_table([a.symbol for a in U.CLASSES[cls]], f"tbl_{cls}")
        ch = {s: v[1] for s, v in q.items() if v[1] is not None}
        if len(ch) > 2:
            o = sorted(ch, key=ch.get, reverse=True)
            ui.bars([U.short(s) for s in o], [ch[s] / 100 for s in o], 300, "Change today", pct=True, signed=True, key=f"mv_{cls}")
    body()
    st.caption(f"Lists reviewed on {U.REVIEWED}.")
    ui.next_step("Banks")
    _popup()


def workspace():
    opts = tools.choices()
    cur = st.session_state.get("ws_symbol", "INDIANB.NS")
    if cur not in opts:
        opts = [cur] + opts
    c = st.columns([3, 1], vertical_alignment="bottom")
    with c[0]:
        s = st.selectbox("Asset", opts, index=opts.index(cur), format_func=lambda x: f"{U.get(x).name} ({U.get(x).cls})")
    st.session_state["ws_symbol"] = s
    with c[1]:
        wl = ui.switch("Watchlist", True, "ws_wl")
    if not wl:
        tools.render(s, "ws")
        return
    a, b = st.columns([4.2, 1.1], gap="medium")
    with b:
        st.markdown("**Watchlist**")
        w = list(dict.fromkeys(["^NSEI", "^NSEBANK", *st.session_state.get("basket", [])]))
        q = data.quotes(w)
        for x in w:
            p, chg, *_ = q[x]
            lab = f"{U.short(x)}  \n{ui.price(p, U.get(x)) if p is not None else 'Not loaded'}" + (f" :{'green' if chg >= 0 else 'red'}[{chg:+.2f}%]" if chg is not None else "")
            if st.button(lab, key=f"wl_{x}", width="stretch", type="secondary"):
                st.session_state["ws_symbol"] = x
                st.rerun()
        st.caption("Shows your analysis set and the two main indices.")
    with a:
        tools.render(s, "ws")
