#!/usr/bin/env python3
"""Find the Xtensa l32r instructions that load a given value (e.g. a string address)."""
import struct, sys
d = open(sys.argv[1], 'rb').read(); B = 0x60000000
for t in sys.argv[2:]:
    t = int(t, 16)
    lits = [i for i in range(0, len(d) - 3, 4) if struct.unpack_from('<I', d, i)[0] == t]
    refs = []
    for L in lits:
        for pc in range(L + 1, min(len(d) - 3, L + 0x40004)):
            if d[pc] & 0xf != 1: continue
            off = (d[pc+1] | d[pc+2] << 8) - 0x10000
            if ((B + pc + 3) & ~3) + (off << 2) == B + L: refs.append(hex(B + pc))
    print(hex(t), 'literals', [hex(B + l) for l in lits], 'l32r', refs)
