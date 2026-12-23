"""The asset list shown in Markets. Reviewed 23 December 2026.

Lists hold up to ten widely held or heavily traded Indian assets per class. They are fixed
on the review date: prices update, the membership does not. Edit the lists here to change them.
"""
from dataclasses import dataclass

REVIEWED = "23 December 2026"


@dataclass(frozen=True)
class Asset:
    symbol: str          # Yahoo Finance symbol, or MF:<AMFI scheme code>
    name: str
    short: str
    cls: str
    unit: str = "₹"
    factor: float = 1.0  # converts the quoted price to the unit below
    usd: bool = False    # True when the source quotes US dollars
    note: str = ""


def _mk(cls, rows):
    return [Asset(r[0], r[1], r[2], cls, *(r[3:] if len(r) > 3 else ())) for r in rows]


CORE_BANKS = ["INDIANB.NS", "PNB.NS", "BANKINDIA.NS", "CENTRALBK.NS"]
CONSUMER_SIX = ["ADFFOODS.NS", "BRITANNIA.NS", "JYOTHYLAB.NS", "MARICO.NS", "SAPPHIRE.NS", "SUNDROP.NS"]
OZ, LB = 31.1034768, 2.20462262

CLASSES = {
    "Banks": _mk("Banks", [
        ("INDIANB.NS", "Indian Bank", "Indian Bank"),
        ("PNB.NS", "Punjab National Bank", "PNB"),
        ("BANKINDIA.NS", "Bank of India", "Bank of India"),
        ("CENTRALBK.NS", "Central Bank of India", "Central Bank"),
        ("SBIN.NS", "State Bank of India", "SBI"),
        ("HDFCBANK.NS", "HDFC Bank", "HDFC Bank"),
        ("ICICIBANK.NS", "ICICI Bank", "ICICI Bank"),
        ("AXISBANK.NS", "Axis Bank", "Axis Bank"),
        ("KOTAKBANK.NS", "Kotak Mahindra Bank", "Kotak Bank"),
        ("BANKBARODA.NS", "Bank of Baroda", "Bank of Baroda"),
    ]),
    "Stocks": _mk("Stocks", [
        ("RELIANCE.NS", "Reliance Industries", "Reliance"),
        ("BHARTIARTL.NS", "Bharti Airtel", "Airtel"),
        ("TCS.NS", "Tata Consultancy Services", "TCS"),
        ("BAJFINANCE.NS", "Bajaj Finance", "Bajaj Finance"),
        ("LT.NS", "Larsen & Toubro", "L&T"),
        ("SUNPHARMA.NS", "Sun Pharmaceutical", "Sun Pharma"),
        ("HINDUNILVR.NS", "Hindustan Unilever", "HUL"),
        ("LICI.NS", "Life Insurance Corporation", "LIC"),
        ("INFY.NS", "Infosys", "Infosys"),
        ("M&M.NS", "Mahindra & Mahindra", "M&M"),
    ]),
    "Indices": _mk("Indices", [
        ("^NSEI", "Nifty 50", "Nifty 50", "pts"),
        ("^NSEBANK", "Nifty Bank", "Nifty Bank", "pts"),
        ("^BSESN", "BSE Sensex", "Sensex", "pts"),
        ("^CNXIT", "Nifty IT", "Nifty IT", "pts"),
        ("^CNXAUTO", "Nifty Auto", "Nifty Auto", "pts"),
        ("^CNXPHARMA", "Nifty Pharma", "Nifty Pharma", "pts"),
        ("^CNXFMCG", "Nifty FMCG", "Nifty FMCG", "pts"),
        ("^CNXPSUBANK", "Nifty PSU Bank", "Nifty PSU Bank", "pts"),
        ("^CNXMETAL", "Nifty Metal", "Nifty Metal", "pts"),
        ("^CNXENERGY", "Nifty Energy", "Nifty Energy", "pts"),
    ]),
    "Commodities": _mk("Commodities", [
        ("GC=F", "Gold (₹ per 10 g)", "Gold", "₹/10g", 10 / OZ, True),
        ("SI=F", "Silver (₹ per kg)", "Silver", "₹/kg", 1000 / OZ, True),
        ("CL=F", "Crude oil WTI (₹ per barrel)", "WTI crude", "₹/bbl", 1.0, True),
        ("BZ=F", "Crude oil Brent (₹ per barrel)", "Brent crude", "₹/bbl", 1.0, True),
        ("NG=F", "Natural gas (₹ per mmBtu)", "Natural gas", "₹/mmBtu", 1.0, True),
        ("HG=F", "Copper (₹ per kg)", "Copper", "₹/kg", LB, True),
        ("ALI=F", "Aluminium (₹ per kg)", "Aluminium", "₹/kg", 0.001, True),
        ("PL=F", "Platinum (₹ per 10 g)", "Platinum", "₹/10g", 10 / OZ, True),
        ("CT=F", "Cotton (₹ per kg)", "Cotton", "₹/kg", LB / 100, True),
        ("ZW=F", "Wheat (₹ per quintal)", "Wheat", "₹/qtl", 100 / 27.2155 / 100, True),
    ]),
    "Currencies": _mk("Currencies", [
        ("INR=X", "US dollar", "USD/INR"),
        ("EURINR=X", "Euro", "EUR/INR"),
        ("GBPINR=X", "British pound", "GBP/INR"),
        ("JPYINR=X", "Japanese yen", "JPY/INR"),
        ("AEDINR=X", "UAE dirham", "AED/INR"),
        ("SGDINR=X", "Singapore dollar", "SGD/INR"),
        ("AUDINR=X", "Australian dollar", "AUD/INR"),
        ("CADINR=X", "Canadian dollar", "CAD/INR"),
        ("CHFINR=X", "Swiss franc", "CHF/INR"),
        ("CNYINR=X", "Chinese yuan", "CNY/INR"),
    ]),
    "Bonds": _mk("Bonds", [
        ("GILT5YBEES.NS", "Nippon 5-year G-Sec ETF", "5Y G-Sec"),
        ("SETF10GILT.NS", "SBI 10-year G-Sec ETF", "10Y G-Sec SBI"),
        ("GSEC10IETF.NS", "ICICI Pru 10-year G-Sec ETF", "10Y G-Sec ICICI"),
        ("LTGILTBEES.NS", "Nippon 8-13 year G-Sec ETF", "Long G-Sec"),
        ("ABGSEC.NS", "Aditya Birla 10-year G-Sec ETF", "10Y G-Sec ABSL"),
        ("EBBETF0430.NS", "Bharat Bond ETF Apr 2030", "Bharat Bond 2030"),
        ("EBBETF0431.NS", "Bharat Bond ETF Apr 2031", "Bharat Bond 2031"),
        ("EBBETF0433.NS", "Bharat Bond ETF Apr 2033", "Bharat Bond 2033"),
    ]),
    "ETFs": _mk("ETFs", [
        ("NIFTYBEES.NS", "Nippon Nifty 50 BeES", "Nifty BeES"),
        ("BANKBEES.NS", "Nippon Bank BeES", "Bank BeES"),
        ("GOLDBEES.NS", "Nippon Gold BeES", "Gold BeES"),
        ("SILVERBEES.NS", "Nippon Silver BeES", "Silver BeES"),
        ("JUNIORBEES.NS", "Nippon Next 50 BeES", "Next 50 BeES"),
        ("PSUBNKBEES.NS", "Nippon PSU Bank BeES", "PSU Bank BeES"),
        ("CPSEETF.NS", "CPSE ETF", "CPSE ETF"),
        ("ITBEES.NS", "Nippon IT BeES", "IT BeES"),
        ("NIF100BEES.NS", "Nippon Nifty 100 BeES", "Nifty 100 BeES"),
        ("MON100.NS", "Motilal Nasdaq 100 ETF", "Nasdaq 100 ETF"),
    ]),
    "Mutual funds": _mk("Mutual funds", [
        ("MF:122639", "Parag Parikh Flexi Cap", "PPFAS Flexi Cap", "₹ NAV"),
        ("MF:118955", "HDFC Flexi Cap", "HDFC Flexi Cap", "₹ NAV"),
        ("MF:118989", "HDFC Mid Cap", "HDFC Mid Cap", "₹ NAV"),
        ("MF:118778", "Nippon India Small Cap", "Nippon Small Cap", "₹ NAV"),
        ("MF:120586", "ICICI Prudential Large Cap", "ICICI Large Cap", "₹ NAV"),
        ("MF:119598", "SBI Large Cap", "SBI Large Cap", "₹ NAV"),
        ("MF:120166", "Kotak Flexi Cap", "Kotak Flexi Cap", "₹ NAV"),
        ("MF:118632", "Nippon India Large Cap", "Nippon Large Cap", "₹ NAV"),
        ("MF:125497", "SBI Small Cap", "SBI Small Cap", "₹ NAV"),
        ("MF:127042", "Motilal Oswal Midcap", "Motilal Midcap", "₹ NAV"),
    ]),
    "REITs & InvITs": _mk("REITs & InvITs", [
        ("EMBASSY.NS", "Embassy Office Parks REIT", "Embassy REIT"),
        ("MINDSPACE.NS", "Mindspace Business Parks REIT", "Mindspace REIT"),
        ("NXST.NS", "Nexus Select Trust REIT", "Nexus REIT"),
        ("BIRET.NS", "Brookfield India REIT", "Brookfield REIT"),
        ("PGINVIT.NS", "PowerGrid InvIT", "PowerGrid InvIT"),
        ("INDIGRID.NS", "IndiGrid InvIT", "IndiGrid InvIT"),
        ("IRBINVIT.NS", "IRB InvIT Fund", "IRB InvIT"),
    ]),
    "Crypto": _mk("Crypto", [
        ("BTC-INR", "Bitcoin", "Bitcoin"), ("ETH-INR", "Ethereum", "Ethereum"),
        ("BNB-INR", "BNB", "BNB"), ("XRP-INR", "XRP", "XRP"), ("SOL-INR", "Solana", "Solana"),
        ("TRX-INR", "TRON", "TRON"), ("DOGE-INR", "Dogecoin", "Dogecoin"),
        ("ADA-INR", "Cardano", "Cardano"), ("LINK-INR", "Chainlink", "Chainlink"),
        ("AVAX-INR", "Avalanche", "Avalanche"),
    ]),
    "Consumer six (project)": _mk("Consumer six (project)", [
        ("ADFFOODS.NS", "ADF Foods", "ADF Foods"),
        ("BRITANNIA.NS", "Britannia Industries", "Britannia"),
        ("JYOTHYLAB.NS", "Jyothy Labs", "Jyothy Labs"),
        ("MARICO.NS", "Marico", "Marico"),
        ("SAPPHIRE.NS", "Sapphire Foods India", "Sapphire Foods"),
        ("SUNDROP.NS", "Sundrop Brands", "Sundrop"),
    ]),
}

CLASS_NOTES = {
    "Banks": "Bank shares belong to the equity asset class (financial services sector). The first four are the project sample.",
    "Stocks": "Ten of the largest non-bank companies with at least a year of trading history. Newer listings such as Jio Platforms and NSE can be reached through search.",
    "Commodities": "Global futures prices converted to rupees. MCX prices also include import duty and local premiums, so levels differ.",
    "Bonds": "Government and PSU bond ETFs, used as tradable stand-ins for the bond market.",
    "REITs & InvITs": "India has fewer than ten actively quoted trusts with usable data.",
    "Mutual funds": "Direct plan, growth option. NAVs come from AMFI data and update once a day.",
    "Crypto": "Not regulated as an investment product in India. Trades all week, so its calendar differs from shares.",
    "Consumer six (project)": "The six-stock portfolio from Point 6 of the project.",
}

VIX = Asset("^INDIAVIX", "India VIX", "India VIX", "Indices", "pts")
BY_SYMBOL = {a.symbol: a for rows in CLASSES.values() for a in rows}
BY_SYMBOL[VIX.symbol] = VIX


def get(symbol: str) -> Asset:
    """Look up an asset; unknown symbols found through search are treated as shares."""
    if symbol in BY_SYMBOL:
        return BY_SYMBOL[symbol]
    unit = "₹" if symbol.endswith((".NS", ".BO")) else ("pts" if symbol.startswith("^") else "")
    return Asset(symbol, symbol, symbol.replace(".NS", "").replace(".BO", ""), "Search", unit)


def short(symbol: str) -> str:
    return get(symbol).short


def is_bank(symbol: str) -> bool:
    return any(a.symbol == symbol for a in CLASSES["Banks"])
