"""Do F8, F9 and the kill key reach the agent on this keyboard? Sends nothing anywhere.

    python scripts/keys.py
"""
import sys
import time

from rtagent.win import Hotkeys

seconds = int(sys.argv[1]) if len(sys.argv) > 1 else 20
seen = lambda name: lambda: print(f"   {name} works", flush=True)
keys = Hotkeys({"f8": seen("F8"), "f9": seen("F9"), "ctrl+alt+q": seen("Ctrl+Alt+Q")})
print(f"Press F8, then F9, then Ctrl+Alt+Q. If nothing shows, try Fn+F8 and Fn+F9. Ends in {seconds} s.", flush=True)
time.sleep(seconds)
keys.close()
