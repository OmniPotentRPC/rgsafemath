"""Use the installed wheel to complete a partial native C state."""
import struct
import sys
from pathlib import Path
from rgsafemath import OrderedF64

partial, full = map(Path, sys.argv[1:])
state = OrderedF64.from_wire(partial.read_bytes())
py = OrderedF64(0x3e775882f16d0001, 4)
py.push(2, -1e16)
py.push(0, 1e16)
state.merge(py)
assert state.finish_bits() == 0
full.write_bytes(state.to_wire())
print("Merged C-owned positions (1, 3) with Python-owned positions (2, 0).")
