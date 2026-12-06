"""Spoken-form numbers on BOTH sides (subtitles write 2018年 / 50% / 0.6, the models mostly 二零一八年 / 百分之五十 / 零点六).
Digit runs glued to a Latin letter on the left stay (ROS2, GPT-4, H800, A2A, V3)."""
import re
D = "零一二三四五六七八九"

def _int(n: int) -> str:
    if n == 0:
        return "零"
    def under_10k(x):
        out, zero = "", False
        for v, u in ((1000, "千"), (100, "百"), (10, "十"), (1, "")):
            q = x // v; x %= v
            if q:
                if zero:
                    out += "零"; zero = False
                out += D[q] + u
            elif out:
                zero = True
        return out
    parts, units, i = [], ["", "万", "亿"], 0
    while n and i < 3:
        n, r = divmod(n, 10000)
        parts.append((r, units[i])); i += 1
    s, prev_small = "", False
    for r, u in reversed(parts):
        if r == 0:
            prev_small = bool(s); continue
        if s and (r < 1000 or prev_small):
            s += "零"
        s += under_10k(r) + u
        prev_small = False
    if s.startswith("一十"):
        s = s[1:]
    return s

def _num(tok: str) -> str:
    if "." in tok:
        a, b = tok.split(".", 1)
        return _int(int(a)) + "点" + "".join(D[int(c)] for c in b if c.isdigit())
    if len(tok) > 1 and tok.startswith("0"):
        return "".join(D[int(c)] for c in tok)
    return _int(int(tok))

def spoken_numbers(s: str) -> str:
    s = re.sub(r"(?<![A-Za-z0-9.\-])(\d+(?:\.\d+)?)\s*[%％]", lambda m: "百分之" + _num(m.group(1)), s)
    s = re.sub(r"(?<![A-Za-z0-9.\-])(\d{4})(?=\s*年)", lambda m: "".join(D[int(c)] for c in m.group(1)), s)
    s = re.sub(r"(?<![A-Za-z0-9.\-])\d+(?:\.\d+)?", lambda m: _num(m.group(0)), s)
    return s

if __name__ == "__main__":
    for t in ["2018年", "50%", "0.6和0.7之间", "61层", "20几年", "600b", "100k", "1到2TB", "ROS2", "GPT-4", "H800", "A2A", "10月", "105", "2025", "10000", "100030", "12", "3.5"]:
        print(t, "->", spoken_numbers(t))
