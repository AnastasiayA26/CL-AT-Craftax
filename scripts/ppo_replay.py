"""Render logged events and episode returns from the repository root with Pillow."""
import gzip
import json
from pathlib import Path
from statistics import mean

from PIL import Image, ImageDraw, ImageFont

out = Path("results/ppo")
ink, teal, blue = "#14293e", "#047968", "#3359b0"


def label(x, y, text, size=20, color=ink, bold=False, anchor="lm"):
    name = "Arial Bold" if bold else "Arial"
    font = ImageFont.truetype(name + ".ttf", size)
    draw.text((x, y), text, font=font, fill=color, anchor=anchor)


with gzip.open("artifacts/runs/compare_test_hybrid_post/episodes/seed_20949.json.gz") as f:
    run = json.load(f)
assert run["goal_success"] and run["n_steps"] == 40
names = ["Древесина", "Верстак", "Деревянная кирка", "Камень", "Каменная кирка", "Железо"]
events = [(i, s["new_achievements"][0]) for i, s in enumerate(run["steps"], 1) if s["new_achievements"]]
assert [k for i, k in events] == run["achievements"]
frames, durations = [], []
for i, step in enumerate(run["steps"], 1):
    image = Image.new("RGB", (880, 400), "#f2f6fa")
    draw = ImageDraw.Draw(image)
    label(32, 38, "Добыть железо", 30, ink, True)
    label(848, 38, "Гибрид после PPO   /   карта 20949", 20, blue, True, "rm")
    draw.rounded_rectangle((32, 85, 423, 322), 18, ink)
    label(55, 119, f"ХОД  {i:02} / 40", 19, "#a9c5e0", True)
    label(55, 172, step["executed_action"], 27, "white", True)
    hit = step["new_achievements"]
    if i == 40:
        label(55, 243, "Железо добыто!", 30, "#66efd1", True)
        label(55, 285, "COLLECT_IRON", 18, "white")
    else:
        label(55, 251, "Новое достижение" if hit else "Нет нового достижения", 20, "#b8dcff")
        if hit:
            label(55, 285, hit[0], 19, "#66efd1", True)
    for j, ((t, _), name) in enumerate(zip(events, names)):
        y = 104 + 40*j
        color = teal if t <= i else "#697a8d"
        draw.ellipse((461,y-8,477,y+8), fill=color if t<=i else None, outline=color,width=2)
        label(492,y,name,22,color,t<=i)
        label(845,y,f"ход {t}" if t<=i else "—",18,color,False,"rm")
    for n in range(40):
        draw.rounded_rectangle((32+n*20,353,48+n*20,367),3,teal if n<i else "#d2dee9")
    frames.append(image)
    durations.append(3000 if i==40 else 1100 if hit else 260)
frames[0].save(out/"iron.gif", save_all=True, append_images=frames[1:], duration=durations, loop=0)

image = Image.new("RGB", (1080, 620), "white")
draw = ImageDraw.Draw(image)
label(40,42,"Средняя сумма наград за завершённую игру",32,ink,True)
label(40,85,"Ученики на данных GPT-OSS     /     первые два цикла — прогрев критика",22)
for j,(model,title,color) in enumerate([("hybrid","Гибрид",teal),("gpt2","GPT-2",blue)]):
    folder = Path("logs/ppo/compare_ppo_"+model)
    episodes = json.loads((folder/"episodes.json").read_text())
    ends = [0]+[json.loads(l)["episodes"] for l in (folder/"updates.jsonl").read_text().splitlines()]
    values = [mean(e["ret"] for e in episodes[a:b]) for a,b in zip(ends,ends[1:])]
    print(title,min(values),max(values))
    x0 = 96+j*520
    label(x0,145,title,25,color,True)
    draw.rectangle((x0,190,x0+48,490),"#eef2f7")
    for n in range(6):
        y=490-n*60
        draw.line((x0,y,x0+416,y),"#d7e1eb",2)
        label(x0-10,y,f"{0.9+n/10:.1f}".replace(".",","),18,ink,False,"rm")
    points=[(x0+32*i,490-(v-.9)*600) for i,v in enumerate(values)]
    draw.line(points,color,4)
    for i,(x,y) in enumerate(points):
        draw.ellipse((x-6,y-6,x+6,y+6),color)
        label(x,516,str(i+1),17,ink,False,"mm")
        if i in [0,13]:
            label(x,y-23,f"{values[i]:.3f}".replace(".",","),18,color,True,"mm")
label(540,562,"Цикл PPO",21,ink,True,"mm")
label(540,597,"В каждом цикле завершаются разные игры. Шкала начинается с 0,9.",19,ink,False,"mm")
image.save(out/"episode-return.png")
