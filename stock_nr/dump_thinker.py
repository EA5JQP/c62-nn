#!/usr/bin/env python3
"""List the layers of a Thinker (thinker10) model resource: op type, input/output shapes."""
import struct, sys
d = open(sys.argv[1], 'rb').read()
(crc, mem_o, ten_o, sca_o, op_o, io_o, st_o, dbg_o, shp_o, par_o, dma_o, _r, total) = struct.unpack_from('<12IQ', d, 16)
cnt, esz, hsz, off = struct.unpack_from('<4I', d, ten_o)
assert esz == 64, esz
T = []
for i in range(cnt):
    b = ten_o + off + i * esz
    memt, memm, dtype, mem_id, scale, zero, ndim = struct.unpack_from('<BBHifiI', d, b)
    dims = struct.unpack_from('<7I', d, b + 20)[:ndim]
    T.append((dims, dtype, scale, memt, mem_id))
op_count, type_count, type_len, hdr, type_off, ops_off, ops_size = struct.unpack_from('<HHBBHII', d, op_o)
types = [d[op_o + type_off + k * type_len: op_o + type_off + (k + 1) * type_len].split(b'\0')[0].decode() for k in range(type_count)]
p = op_o + ops_off
dt = {0x6901: 'i8', 0x6902: 'i16', 0x6904: 'i32', 0x6608: 'f64', 0x6604: 'f32', 0x7501: 'u8'}
for i in range(op_count):
    op_id, attr_o, tens_o, sc_o, tot, nin, nout, ntmp, nsc = struct.unpack_from('<7HBB', d, p)
    ids = struct.unpack_from('<%dI' % (nin + nout + ntmp), d, p + tens_o)
    attrs = d[p + attr_o: p + tens_o]
    fmt = lambda t: '%s%s%s' % ('x'.join(map(str, T[t][0])) or 's', dt.get(T[t][1], hex(T[t][1])), '' if T[t][3] != 0 or True else '')
    ins = ' '.join('t%d:%s' % (t, fmt(t)) for t in ids[:nin])
    outs = ' '.join('t%d:%s' % (t, fmt(t)) for t in ids[nin:nin + nout])
    ai = list(struct.unpack_from('<%di' % (len(attrs) // 4), attrs))[:14]
    print('%3d %-18s %s -> %s' % (i, types[op_id], ins, outs))
    if len(sys.argv) > 2: print('      attrs', ai)
    p += tot
