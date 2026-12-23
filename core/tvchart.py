"""Interactive price chart built on TradingView Lightweight Charts (Apache 2.0, bundled locally)."""
import functools
import json

import numpy as np
import pandas as pd
import streamlit as st

from . import indicators as I
from .config import ASSETS
from .ui import is_dark, theme


@functools.lru_cache
def _lib():
    return (ASSETS / "lightweight-charts.standalone.production.js").read_text(encoding="utf-8")


def _ser(s, intraday):
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    t = (s.index - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1) if intraday else s.index.strftime("%Y-%m-%d")
    return [{"time": int(a) if intraday else a, "value": round(float(b), 6)} for a, b in zip(t, s)]


def chart(df, title, kind="Candles", overlays=(), panes=(), volume=True, markers=None, compare=None, intraday=False,
          height=540, log=False, ohlc=True, show_from=None):
    """df: OHLCV. overlays/panes: indicator names. markers: list of (date, 'buy'|'sell'). compare: {name: close series}."""
    t = theme()
    if not len(df):
        st.info("No prices to draw for this range yet.")
        return
    c = df["Close"]
    tm = [int(x) for x in (df.index - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)] if intraday else \
        list(df.index.strftime("%Y-%m-%d"))
    S = t["series"]
    cfg = {"title": title, "kind": kind if ohlc else ("Area" if kind == "Area" else "Line"), "intraday": intraday, "log": log,
           "rows": [[a, *[round(float(v), 6) for v in r]] for a, r in zip(tm, df[["Open", "High", "Low", "Close", "Volume"]].to_numpy())],
           "volume": bool(volume and (df["Volume"] > 0).mean() > .3), "lines": [], "panes": [], "marks": [], "cmp": [],
           "t": {k: t[k] for k in ("panel", "raised", "line", "text", "muted", "gold", "up", "down")}, "dark": is_dark(),
           "sep": t["line"], "main": height, "from": str(show_from) if show_from is not None else None}
    if compare:
        cfg["kind"] = "Line"
        cfg["cmp"] = [{"name": k, "color": v[1], "data": _ser(v[0], intraday)} for k, v in compare.items()]
        cfg["volume"] = False
    pal = iter([S[0], S[1], S[4], S[2], S[3], S[6]])
    for o in overlays:
        if o.startswith(("SMA", "EMA")):
            f, n = o.split()
            cfg["lines"].append({"name": o, "color": next(pal), "data": _ser((I.sma if f == "SMA" else I.ema)(c, int(n)), intraday)})
        elif o == "Bollinger":
            col = next(pal)
            for nm, s in zip(("BB mid", "BB up", "BB low"), I.bollinger(c)):
                cfg["lines"].append({"name": nm, "color": col, "data": _ser(s, intraday), "thin": True})
        elif o == "Supertrend":
            cfg["lines"].append({"name": o, "color": next(pal), "data": _ser(I.supertrend(df)[1], intraday)})
    for p in panes:
        if p == "RSI":
            cfg["panes"].append({"name": "RSI 14", "levels": [30, 70], "s": [{"color": S[4], "data": _ser(I.rsi(c), intraday)}]})
        elif p == "MACD":
            a, b, h = I.macd(c)
            cfg["panes"].append({"name": "MACD 12 26 9", "hist": _ser(h, intraday),
                                 "s": [{"color": S[1], "data": _ser(a, intraday)}, {"color": S[2], "data": _ser(b, intraday)}]})
        elif p == "ADX":
            cfg["panes"].append({"name": "ADX 14", "levels": [25], "s": [{"color": S[0], "data": _ser(I.adx(df)[0], intraday)}]})
        elif p == "ATR":
            cfg["panes"].append({"name": "ATR 14", "s": [{"color": S[3], "data": _ser(I.atr(df), intraday)}]})
    for d, side in markers or []:
        cfg["marks"].append({"time": pd.Timestamp(d).strftime("%Y-%m-%d"), "side": side})
    js = json.dumps(cfg).replace("</", "<\\/")
    st.iframe(_HTML.replace("/*LIB*/", _lib()).replace("/*CFG*/", js), height=height + 120 * len(cfg["panes"]))


_HTML = r"""<!doctype html><html><head><meta charset="utf-8"><style>
*{box-sizing:border-box}html,body{margin:0;height:100%;font-family:Manrope,-apple-system,"Segoe UI",Roboto,sans-serif}
#w{position:relative;height:100%;display:flex;border:1px solid var(--line);border-radius:8px;overflow:hidden;background:var(--panel)}
#w:fullscreen{border:0;border-radius:0}
#b{width:40px;flex:none;border-right:1px solid var(--line);display:flex;flex-direction:column;align-items:center;gap:2px;padding:6px 0}
#b button{width:32px;height:32px;border:0;border-radius:5px;background:none;color:var(--muted);cursor:pointer;display:grid;place-items:center}
#b button:hover{background:var(--raised);color:var(--text)}#b button.on{background:var(--gold);color:#0A1220}
#b button:focus-visible{outline:2px solid var(--gold)}#b hr{width:22px;border:0;border-top:1px solid var(--line);margin:4px 0}
#c{flex:1;min-width:0;position:relative}#g{position:absolute;inset:0}
#l{position:absolute;left:10px;top:7px;z-index:5;font-size:12px;color:var(--muted);pointer-events:none;line-height:1.55;max-width:calc(100% - 90px)}
#l b{color:var(--text);font-size:13px}#l i{font-style:normal;margin-right:9px;white-space:nowrap;display:inline-block}
.pn{position:absolute;left:10px;z-index:5;font-size:11px;color:var(--muted);pointer-events:none}
#h{position:absolute;left:50%;transform:translateX(-50%);bottom:34px;z-index:6;background:var(--raised);color:var(--text);font-size:12px;padding:5px 11px;border-radius:5px;display:none}
</style></head><body><div id="w"><div id="b" role="toolbar" aria-label="Drawing tools"></div><div id="c"><div id="g"></div><div id="l"></div><div id="h" role="status"></div></div></div>
<script>/*LIB*/</script><script>
const C=/*CFG*/,T=C.t,L=LightweightCharts,$=i=>document.getElementById(i),R=document.documentElement.style;
for(const k in T)R.setProperty('--'+k,T[k]);
const nf=v=>v==null?'':Math.abs(v)>=1000?v.toLocaleString('en-IN',{maximumFractionDigits:Math.abs(v)>=100000?0:2}):v.toFixed(Math.abs(v)<1?4:2);
const last=C.rows[C.rows.length-1][4],prec=last<1?5:last<10?4:2;
const ch=L.createChart($('g'),{autoSize:true,layout:{background:{color:T.panel},textColor:T.muted,fontFamily:'Manrope,"Segoe UI",sans-serif',fontSize:11,panes:{separatorColor:C.sep,separatorHoverColor:T.raised}},
 grid:{vertLines:{color:T.line+'55'},horzLines:{color:T.line+'88'}},crosshair:{mode:0,vertLine:{color:T.muted,labelBackgroundColor:T.raised},horzLine:{color:T.muted,labelBackgroundColor:T.raised}},
 rightPriceScale:{borderColor:T.line,mode:C.cmp.length?2:C.log?1:0,scaleMargins:{top:.12,bottom:C.volume?.24:.08}},timeScale:{borderColor:T.line,timeVisible:C.intraday,secondsVisible:false,rightOffset:4},localization:{locale:'en-IN'}});
const f={priceFormat:{type:'price',precision:prec,minMove:Math.pow(10,-prec)}};let M;
if(C.kind==='Candles'){M=ch.addSeries(L.CandlestickSeries,{upColor:T.up,downColor:T.down,borderVisible:false,wickUpColor:T.up,wickDownColor:T.down,...f});M.setData(C.rows.map(r=>({time:r[0],open:r[1],high:r[2],low:r[3],close:r[4]})))}
else if(C.kind==='Bars'){M=ch.addSeries(L.BarSeries,{upColor:T.up,downColor:T.down,...f});M.setData(C.rows.map(r=>({time:r[0],open:r[1],high:r[2],low:r[3],close:r[4]})))}
else if(C.kind==='Area'){M=ch.addSeries(L.AreaSeries,{lineColor:T.gold,topColor:T.gold+'55',bottomColor:T.gold+'05',lineWidth:2,...f});M.setData(C.rows.map(r=>({time:r[0],value:r[4]})))}
else{M=ch.addSeries(L.LineSeries,{color:T.gold,lineWidth:2,...f});M.setData(C.rows.map(r=>({time:r[0],value:r[4]})))}
const by=new Map(C.rows.map((r,i)=>[String(r[0]),i]));let V;
if(C.volume){V=ch.addSeries(L.HistogramSeries,{priceScaleId:'v',priceFormat:{type:'volume'},lastValueVisible:false,priceLineVisible:false});V.priceScale().applyOptions({scaleMargins:{top:.82,bottom:0}});V.setData(C.rows.map(r=>({time:r[0],value:r[5],color:(r[4]>=r[1]?T.up:T.down)+'66'})))}
const ex=[];
for(const l of C.lines){const s=ch.addSeries(L.LineSeries,{color:l.color,lineWidth:l.thin?1:2,lastValueVisible:false,priceLineVisible:false,crosshairMarkerVisible:false,...f});s.setData(l.data);ex.push([l,s])}
for(const l of C.cmp){const s=ch.addSeries(L.LineSeries,{color:l.color,lineWidth:2,priceLineVisible:false,...f});s.setData(l.data);ex.push([l,s])}
C.panes.forEach((p,i)=>{let a;if(p.hist){a=ch.addSeries(L.HistogramSeries,{lastValueVisible:false,priceLineVisible:false},i+1);a.setData(p.hist.map(d=>({...d,color:(d.value>=0?T.up:T.down)+'99'})))}
 for(const q of p.s){const s=ch.addSeries(L.LineSeries,{color:q.color,lineWidth:1.5,priceLineVisible:false,lastValueVisible:p.s.length<2},i+1);s.setData(q.data);a=a||s}
 for(const v of p.levels||[])a.createPriceLine({price:v,color:T.muted,lineWidth:1,lineStyle:2,axisLabelVisible:false})});
const P=ch.panes();P.forEach((p,i)=>p.setStretchFactor(i?120:C.main));
if(C.marks.length)L.createSeriesMarkers(M,C.marks.filter(m=>by.has(m.time)).map(m=>({time:m.time,position:m.side==='buy'?'belowBar':'aboveBar',shape:m.side==='buy'?'arrowUp':'arrowDown',color:m.side==='buy'?T.up:T.down,text:C.marks.length>16?'':m.side==='buy'?'Buy':'Sell'})));
if(C.from&&C.from<=C.rows[C.rows.length-1][0])ch.timeScale().setVisibleRange({from:C.from<C.rows[0][0]?C.rows[0][0]:C.from,to:C.rows[C.rows.length-1][0]});else ch.timeScale().fitContent();
const esc=s=>String(s).replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]));
function leg(p){let i=p&&p.time!=null?by.get(String(typeof p.time==='object'?`${p.time.year}-${String(p.time.month).padStart(2,'0')}-${String(p.time.day).padStart(2,'0')}`:p.time)):C.rows.length-1;if(i==null)i=C.rows.length-1;
 const r=C.rows[i],q=C.rows[Math.max(0,i-1)],d=(r[4]/q[4]-1)*100,k=d>=0?T.up:T.down;let h=`<b>${esc(C.title)}</b>&nbsp; `;
 if(C.kind==='Candles'||C.kind==='Bars')h+=`<i>O ${nf(r[1])}</i><i>H ${nf(r[2])}</i><i>L ${nf(r[3])}</i>`;h+=`<i>C <span style="color:${k}">${nf(r[4])} (${d>=0?'+':''}${d.toFixed(2)}%)</span></i>`;if(C.volume&&r[5])h+=`<i>Vol ${r[5].toLocaleString('en-IN',{notation:'compact'})}</i>`;h+='<br>';
 for(const[l,s]of ex){const v=p&&p.seriesData?p.seriesData.get(s):null,x=v?v.value:(l.data.length?l.data[l.data.length-1].value:null);h+=`<i><span style="color:${l.color}">━</span> ${esc(l.name)} ${nf(x)}</i>`}$('l').innerHTML=h}
leg();ch.subscribeCrosshairMove(leg);
function labels(){document.querySelectorAll('.pn').forEach(e=>e.remove());let y=0;P.forEach((p,i)=>{if(i){const e=document.createElement('div');e.className='pn';e.style.top=(y+5)+'px';e.textContent=C.panes[i-1].name;$('c').appendChild(e)}y+=p.getHeight()+1})}
setTimeout(labels,60);new ResizeObserver(()=>setTimeout(labels,60)).observe($('c'));$('c').addEventListener('mouseup',()=>setTimeout(labels,30));
/* drawing tools */
const key='bs:'+C.title+(C.intraday?':i':'');let D=[],mode=null,A=null,objs=[];try{D=JSON.parse(localStorage.getItem(key)||'[]')}catch(e){}
const save=()=>{try{localStorage.setItem(key,JSON.stringify(D))}catch(e){}};
const hint=t=>{$('h').textContent=t||'';$('h').style.display=t?'block':'none'};
function draw(){objs.forEach(o=>o.s?ch.removeSeries(o.s):M.removePriceLine(o.p));objs=[];for(const d of D){
 if(d.k==='h')objs.push({p:M.createPriceLine({price:d.a.p,color:T.gold,lineWidth:1,lineStyle:0,title:''})});
 else if(d.k==='t'&&d.a.t!==d.b.t){const z=[d.a,d.b].sort((x,y)=>x.t<y.t?-1:1),s=ch.addSeries(L.LineSeries,{color:T.gold,lineWidth:2,lastValueVisible:false,priceLineVisible:false,crosshairMarkerVisible:false,autoscaleInfoProvider:()=>null});s.setData(z.map(q=>({time:q.t,value:q.p})));objs.push({s})}
 else if(d.k==='f')for(const x of[0,.236,.382,.5,.618,.786,1])objs.push({p:M.createPriceLine({price:d.b.p+(d.a.p-d.b.p)*x,color:T.muted,lineWidth:1,lineStyle:2,title:(x*100).toFixed(1)+'%'})})}}
function set(m){mode=mode===m?null:m;A=null;document.querySelectorAll('#b button').forEach(b=>b.classList.toggle('on',b.dataset.m===mode&&!!mode));hint({t:'Click two points to draw a trend line',h:'Click a price level',f:'Click the high, then the low',m:'Click two points to measure'}[mode])}
ch.subscribeClick(p=>{if(!mode||!p.point||!p.time)return;const q={t:typeof p.time==='object'?`${p.time.year}-${String(p.time.month).padStart(2,'0')}-${String(p.time.day).padStart(2,'0')}`:p.time,p:M.coordinateToPrice(p.point.y)};
 if(mode==='h'){D.push({k:'h',a:q});save();draw();set(null);return}if(!A){A=q;hint('Now click the second point');return}
 if(mode==='m'){const n=Math.abs(by.get(String(q.t))-by.get(String(A.t)));const x=(q.p/A.p-1)*100;A=null;hint(`${x>=0?'+':''}${x.toFixed(2)}% over ${n} bars. Click two more points, or press Esc.`);return}
 D.push({k:mode,a:A,b:q});save();draw();set(null)});
const I={t:'<path d="M3 15 15 3"/><circle cx="3" cy="15" r="1.6"/><circle cx="15" cy="3" r="1.6"/>',h:'<path d="M2 9h14"/><circle cx="9" cy="9" r="1.6"/>',f:'<path d="M2 3h14M2 7h14M2 11h14M2 15h14"/>',m:'<path d="M2 12 12 2l4 4L6 16zM6 8l2 2M9 5l2 2"/>',x:'<path d="M3 5h12M7 5V3h4v2M5 5l1 11h6l1-11"/>',z:'<path d="M2 6V2h4M12 2h4v4M16 12v4h-4M6 16H2v-4"/>',s:'<path d="M2 5h3l1-2h6l1 2h3v10H2z"/><circle cx="9" cy="10" r="3"/>',r:'<path d="M15 9A6 6 0 1 1 13 4.5M15 2v4h-4"/>'};
function btn(k,t,fn,m){const b=document.createElement('button');b.title=t;b.setAttribute('aria-label',t);if(m)b.dataset.m=m;b.innerHTML=`<svg width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">${I[k]}</svg>`;b.onclick=fn;$('b').appendChild(b)}
btn('t','Trend line',()=>set('t'),'t');btn('h','Horizontal line',()=>set('h'),'h');btn('f','Fibonacci levels',()=>set('f'),'f');btn('m','Measure',()=>set('m'),'m');btn('x','Clear drawings',()=>{D=[];save();draw();set(null)});
$('b').appendChild(document.createElement('hr'));btn('r','Reset view',()=>{ch.timeScale().fitContent();ch.priceScale('right').applyOptions({autoScale:true})});btn('s','Save as image',()=>{const a=document.createElement('a');a.href=ch.takeScreenshot().toDataURL();a.download=C.title.replace(/[^\w ]/g,'')+'.png';a.click()});btn('z','Full screen',()=>document.fullscreenElement?document.exitFullscreen():$('w').requestFullscreen());
document.addEventListener('keydown',e=>{if(e.key==='Escape')set(null)});draw();
</script></body></html>"""
