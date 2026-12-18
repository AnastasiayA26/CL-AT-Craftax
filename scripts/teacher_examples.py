"""Draw the prompt comparison and highlight excerpts from Qwen's logged responses."""
from pathlib import Path
import gzip
import json
from PIL import Image, ImageDraw, ImageFont

out = Path("results/zero_shot")
ink, blue, teal, red = "#132b45","#395bab","#047966","#b51b32"
def text(x,y,s,size=22,color=ink,bold=False,anchor="lm"):
    font=ImageFont.truetype("Arial Bold.ttf" if bold else "Arial.ttf",size)
    draw.text((x,y),s,font=font,fill=color,anchor=anchor)

image=Image.new("RGB",(1120,630),"white")
draw=ImageDraw.Draw(image)
text(38,44,"Как уточнение рецепта изменило число побед",34,ink,True)
for i,(color,title) in enumerate([(blue,"v1 · без указания количества"),(teal,"v2 · две единицы древесины")]):
    x=40+420*i
    draw.rounded_rectangle((x,88,x+26,105),4,color)
    text(x+38,97,title)
goals=["place_table","make_wood_pickaxe","collect_stone","make_stone_pickaxe","collect_iron"]
for i,title in enumerate(["Верстак","Деревянная кирка","Камень","Каменная кирка","Железо"]):
    text(38,227+79*i,title,22)
for j,(name,folders) in enumerate([
    ("Qwen3-8B",["zero_shot","zero_shot_v2_qwen3_8b"]),
    ("GPT-OSS-20B",["zero_shot_gptoss20b_low","zero_shot_v2_gptoss20b_low"])
]):
    x=275+j*422
    totals=[]
    text(x,160,name,26,ink,True)
    for k,folder in enumerate(folders):
        runs=[]
        for file in (Path("artifacts/runs")/folder/"episodes").glob("seed_*.json.gz"):
            with gzip.open(file) as f:
                runs.append(json.load(f))
        totals.append(sum(r["goal_success"] for r in runs))
        for i,goal in enumerate(goals):
            wins=[r["goal_success"] for r in runs if r["goal_id"]==goal]
            assert len(wins)==6
            n=sum(wins)
            color=(blue,teal)[k]
            y=213+79*i+27*k
            for b in range(6):
                draw.rounded_rectangle((x+49*b,y-9,x+49*b+44,y+9),4,color if b<n else "#e8edf4")
            text(x+303,y,f"{n}/6",20,color,True)
    text(x,596,f"{totals[0]}/30  →  {totals[1]}/30   ({totals[1]-totals[0]:+d})",25,ink,True)
text(38,596,"Всего побед",22,ink,True)
image.save(out/"prompt-comparison.png")

with gzip.open("artifacts/runs/zero_shot/episodes/seed_30029.json.gz") as f:
    steps=json.load(f)["steps"]
image=Image.new("RGB",(1080,350),"#fff5f5")
draw=ImageDraw.Draw(image)
for y,t,context,claim in [
    (35,121,"I am facing iron directly in front of me (west),","so I can collect it by using the DO action."),
    (201,126,"As the iron is directly in front of me,","I should attempt to collect it again with the DO action.")
]:
    assert context+" "+claim in steps[t-1]["reasoning"]
    text(32,y,f"ХОД {t}   /   DO",21,red,True)
    text(32,y+48,context,26)
    text(32,y+90,claim,28,red,True)
draw.line((32,163,1048,163),"#e9c2c8",2)
image.save(out/"qwen-errors.png")
