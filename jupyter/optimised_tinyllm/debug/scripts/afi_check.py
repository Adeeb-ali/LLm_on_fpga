from pynq import MMIO
for i in range(4):
    m = MMIO(0xF8008000 + 0x1000*i, 0x20)
    print("HP%d RDCHAN_CTRL=0x%x WRCHAN_CTRL=0x%x" % (i, m.read(0x00), m.read(0x14)))
