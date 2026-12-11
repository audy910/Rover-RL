import sys
from PIL import Image

src = sys.argv[1]                       # e.g. level3_pivot.png
out = src.rsplit(".", 1)[0] + ".gif"

with open(src, "rb") as f:
    head = f.read(12)
if head[:3] == b"GIF":
    print("This is already a GIF with the wrong ending: just rename it to .gif")
elif head[4:8] == b"ftyp":
    print("This is an MP4 with the wrong ending: rename it to .mp4 and upload it to Drive")
else:
    img = Image.open(src)
    n = getattr(img, "n_frames", 1)
    print(f"{n} frames")
    frames, durations = [], []
    for i in range(n):
        img.seek(i)
        frames.append(img.convert("RGB"))
        durations.append(img.info.get("duration", 200))
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    print("saved", out)