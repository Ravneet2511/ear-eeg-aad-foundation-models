"""Always-on-top popup that beeps every 2 s until clicked (anywhere on it, or OK, or close).

    python scripts/alert.py "Title" "Message" [rising]
Dismissal time is appended to logs/alerts.log.
"""
import sys
import threading
import time
import tkinter as tk
import winsound
from pathlib import Path

LOG = Path(__file__).resolve().parents[1] / "logs" / "alerts.log"
title = sys.argv[1] if len(sys.argv) > 1 else "EEG AAD"
msg = sys.argv[2] if len(sys.argv) > 2 else "Job finished"
tones = (800, 1000, 1300) if len(sys.argv) > 3 and sys.argv[3] == "rising" else (1000, 1000)

stop = threading.Event()


def beeper():
    while not stop.is_set():
        for f in tones:
            if stop.is_set():
                return
            winsound.Beep(f, 250)
        stop.wait(2.0)


def dismiss(_=None):
    stop.set()
    with LOG.open("a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\tdismissed\t{title}\t{msg}\n")
    root.destroy()


root = tk.Tk()
root.title(title)
root.attributes("-topmost", True)
root.geometry("+80+80")
root.configure(bg="#fff4d6")
tk.Label(root, text=title, font=("Segoe UI", 14, "bold"), bg="#fff4d6").pack(padx=24, pady=(18, 4))
tk.Label(root, text=msg, font=("Segoe UI", 11), bg="#fff4d6", wraplength=420).pack(padx=24, pady=4)
tk.Button(root, text="OK - stop beeping", font=("Segoe UI", 11), command=dismiss).pack(pady=(8, 18))
root.bind("<Button-1>", dismiss)
root.protocol("WM_DELETE_WINDOW", dismiss)
with LOG.open("a") as fh:
    fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}\tshown\t{title}\t{msg}\n")
threading.Thread(target=beeper, daemon=True).start()
root.mainloop()
