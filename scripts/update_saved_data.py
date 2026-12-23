"""Downloads every asset in the app and stores it as the backup copy in data/snapshot.

Run it on your computer:  python scripts/update_saved_data.py
Then upload the changed files to GitHub. The online app uses them whenever Yahoo Finance is not reachable.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import data  # noqa: E402
from core import universe as U  # noqa: E402


def main():
    ok, bad = 0, []
    todo = list(U.BY_SYMBOL)
    for i, s in enumerate(todo, 1):
        df = None
        for wait in (0, 3, 10):
            time.sleep(wait)
            try:
                df = data._live(s)
                break
            except Exception:
                continue
        if df is None:
            bad.append(U.short(s))
            print(f"[{i}/{len(todo)}] {U.short(s)}: not available")
            continue
        old = data.SNAP / data._fname(s)
        cols = data.COLS if data._has_ohlc(df) else ["Close"]
        df[cols].round(5).to_csv(old)
        ok += 1
        print(f"[{i}/{len(todo)}] {U.short(s)}: {len(df)} days, to {df.index[-1].date()}")
        time.sleep(0.4)
    print(f"\nSaved {ok} assets." + (f" Not available: {', '.join(bad)}. Their old copies were kept." if bad else ""))


if __name__ == "__main__":
    main()
