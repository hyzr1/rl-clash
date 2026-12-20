"""Locate the red X on a completed Naughty or Nice result, never the reward."""
import struct
import subprocess


def close_position(frame):
    if len(frame) < 16:
        return None
    w, h, fmt = struct.unpack_from('<III', frame)
    offset = len(frame) - 4*w*h
    if fmt not in (1, 2) or offset not in (12, 16) or h < w or w < 240:
        return None

    def rgb(x, y):
        i = offset + 4*(int(y)*w + int(w*x))
        return frame[i:i+3]

    def blue(c):
        r, g, b = c
        return b > 210 and 105 < g < 205 and r < 110 and b-g > 48

    def gold(c):
        r, g, b = c
        return r > 220 and 145 < g < 235 and b < 125 and g-b > 80

    def red(c):
        r, g, b = c
        return r > 190 and r > max(g, b)+80

    def banner(c):
        r, g, b = c
        return (g > 90 and g > r+40 and g > b+35) or (r > 135 and r > max(g,b)+75)

    step = max(1, w//210)
    # Require one centered, labeled Close or Add to tree button, not a choice.
    for j in range(h//2+int(.44*w), min(h-int(.05*w), h//2+int(.76*w)), step):
        if not all(32 < r < 115 and r > g*1.7 and b < 65
                   for r,g,b in (rgb(x,j) for x in (.18,.82))):
            continue
        if not any(all(color(rgb(x,j+dy*w)) for x in (.32,.68) for dy in (-.025,0,.025))
                   for color in (blue,gold)):
            continue
        if sum(min(rgb(x/100,j)) > 205 for x in range(44,57)) >= 2:
            break
    else:
        return None

    # Use the ribbon and info icon to localize the X, even on cropped displays.
    for y in range(max(1,h//2-int(.69*w)), h//2-int(.32*w), step):
        if not any(blue(rgb(x/100,y)) for x in range(4,14)):
            continue
        if not all(g > 85 and g > r+38 and g > b+45
                   for r,g,b in (rgb(x,y) for x in (.17,.22,.78,.83))):
            continue
        if not any(banner(rgb(.1,k)) and banner(rgb(.9,k))
                   for k in range(y+int(.12*w), y+int(.31*w), step)):
            continue
        # White cross flanked by red on both sides. Never tap a fixed location.
        for x in range(860,965,3):
            cx = x/1000
            if min(rgb(cx,y)) < 210:
                continue
            if all(red(rgb(cx+dx,y)) for dx in (-.024,.024)) and all(
                    red(rgb(cx,y+dy*w)) for dy in (-.021,.021)):
                return int(w*cx), y
    return None



def probe(adb,serial):
    try:
        def capture():
            return close_position(subprocess.check_output([str(adb),'-s',serial,'exec-out','screencap'],
            timeout=5,creationflags=subprocess.CREATE_NO_WINDOW,stderr=subprocess.DEVNULL))
        first = capture()
        if first:
            second = capture()
            if second and max(abs(a-b) for a,b in zip(first,second)) <= 8:
                return second
    except (OSError,subprocess.SubprocessError,ValueError):
        return None
