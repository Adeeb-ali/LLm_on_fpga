"""Chat with TinyChat-Z2 v2 (whole token on the FPGA) from the terminal.

    cd /home/xilinx/jupyter_notebooks/optimised_tinyllm
    sudo python3 chat.py

Type a message and press Enter. Type 'exit' to quit.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
from tinychat2 import TinyChat2  # noqa: E402

print("Loading TinyChat-Z2 v2 (FPGA overlay + 172 MB weights, about 12 s)...")
tc = TinyChat2()
print("\nReady. Type your message (or 'exit').\n")
while True:
    try:
        q = input("YOU: ").strip()
    except (EOFError, KeyboardInterrupt):
        break
    if q.lower() in ("exit", "quit"):
        break
    if not q:
        continue
    print("TINYCHAT: ", end="", flush=True)
    tc.chat(q, max_new_tokens=256)
    print()
