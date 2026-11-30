"""Flag PCIN>>17 cascades and 0-bit-input multipliers in a Vivado synth log (they broke v2.0/v2.1).

    python3 dsp_scan.py <runme.log>
"""
import sys


def rows(path):
    txt = open(path, errors="replace").read()
    s = txt.index("DSP Final Report")
    for line in txt[s:s + 400000].split("\n"):
        if line.startswith("|") and "Module Name" not in line:
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            if len(c) >= 14:
                yield c
        elif line.startswith("Report") and "DSP" not in line:
            break


def main():
    n = 0
    cascades, zero = [], []
    for c in rows(sys.argv[1]):
        n += 1
        module, mapping, aw, bw = c[0], c[1], c[2], c[3]
        if "PCIN>>17" in mapping:
            cascades.append((module, mapping))
        if "*" in mapping and ("0" in (aw, bw)):
            zero.append((module, mapping, aw, bw))
    print("DSP slices in report: %d" % n)
    print("PCIN>>17 cascade slices: %d" % len(cascades))
    for m in cascades:
        print("   ", *m)
    print("multiplier slices with a 0-bit A/B input: %d" % len(zero))
    for m in zero:
        print("   ", *m)
    ok = not cascades and not zero
    print("RESULT:", "CLEAN" if ok else "SUSPICIOUS")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
