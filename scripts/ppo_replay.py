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


directions={"UP":(0,-1),"DOWN":(0,1),"LEFT":(-1,0),"RIGHT":(1,0)}


def draw_board(draw,state,world,left,top,follow,highlight):
    row,col=state["position"]
    if follow:
        left = min(max(left,col-7),col-5)
        top = min(max(top,row-9),row-4)
    for a,line in enumerate(state["tiles"]):
        for b,tile in enumerate(line):
            world[col+b-5,row+a-4]=tile
    for (u,v),tile in world.items():
        if not (left<=u<left+13 and top<=v<top+14):
            continue
        x,y=25+(u-left)*40,88+(v-top)*40
        def box(a,b,c,d,fill):
            draw.rectangle((x+a,y+b,x+c,y+d),fill)
        box(0,0,39,39,{"WATER":"#368ec5","SAND":"#e7c585","LAVA":"#ed6530","PATH":"#a78e76"}.get(tile,"#76ab68"))
        if tile in ("GRASS","TREE"):
            p=(u*9+v*13)%26
            box(p,26,p+3,31,"#608e51")
            box(p+4,24,p+6,28,"#608e51")
        if tile=="PLANT":
            box(8,28,31,33,"#764d2d")
            box(18,13,22,29,"#154730")
            box(6,10,17,18,"#16553e")
            box(22,5,33,15,"#16553e")
            box(8,10,15,14,"#d4f86c")
            box(24,6,31,11,"#d4f86c")
        if tile=="TREE":
            box(16,23,23,37,"#70472f")
            box(4,11,35,28,"#185542")
            box(10,4,29,25,"#247453")
            box(11,5,21,10,"#55a960")
            box(6,13,14,18,"#55a960")
        if tile in ("STONE","COAL","IRON"):
            box(0,0,39,39,"#536270")
            box(1,1,37,35,"#8793a0")
            box(3,3,29,6,"#b7c5c6")
            box(29,23,37,35,"#73808c")
            if tile!="STONE":
                for h,k in [(6,19),(16,10),(22,24)]:
                    box(h,k,h+9,k+8,"#273545" if tile=="COAL" else "#a94e31")
                    if tile=="IRON":
                        box(h,k,h+7,k+4,"#ffbe86")
        if tile=="CRAFTING_TABLE":
            box(3,5,36,35,"#553825")
            box(5,6,34,27,"#dfa559")
            for h in (14,24):
                box(h,6,h+1,27,"#754527")
            box(5,16,34,18,"#754527")
    for mx,my,mob in state.get("mobs",[]):
        x,y=25+(col-left+mx-5)*40,88+(row-top+my-4)*40
        if mob=="MOB_ARROW":
            draw.line((x+10,y+30,x+30,y+10),"white",4)
            continue
        box(6,5,33,27,"#233244")
        box(8,7,31,24,{"ZOMBIE":"#a6da59","COW":"#dba672","SKELETON":"#dedede"}[mob])
        box(11,26,28,35,"#914577" if mob=="ZOMBIE" else "#533c34")
        for h in (11,23):
            box(h,13,h+5,18,"#ae2023" if mob=="ZOMBIE" else ink)
        box(16,21,23,23,ink)
        if mob=="ZOMBIE":
            draw.rectangle((x+2,y+2,x+37,y+37),outline="#f54d42",width=2)
    x,y=25+(col-left)*40,88+(row-top)*40
    dx,dy=directions[state["facing"]]
    tx,ty=x+40*dx,y+40*dy
    draw.rectangle((tx+1,ty+1,tx+38,ty+38),"#ffda65" if highlight else None,"#ffed86",3)
    draw.ellipse((x,y,x+39,y+39),"#172637","white",2)
    box(11,23,28,32,"#338bff")
    box(10,10,29,22,"#ffd49e")
    box(8,9,31,13,"#ffac29")
    box(12,5,27,11,"#ffcf49")
    for h in (14,23):
        box(h+dx,16+dy,h+2+dx,19+dy,ink)
    draw.line((x+20+dx*16,y+20+dy*16,x+20+dx*24,y+20+dy*24),"white",5)
    return left,top


def compare_openings():
    global draw
    clips = []
    for stem, folder, title, moves in [
        ("teacher", "dataset_gptoss","GPT-OSS-20B",[
            ("LEFT","Дерево слева. Сначала повернусь.","Агент смотрит на дерево."),
            ("DO","Теперь можно срубить дерево.","Получена первая древесина."),
            ("UP","На севере есть ещё одно дерево.","Агент пошёл на север."),
            ("UP","Нужно приблизиться к камню.","Перед агентом дерево."),
            ("LEFT","Камень к северо-западу.","Агент пошёл на запад.")]),
        ("hnet","compare_test_hnet_f_grid_pre","H-Net",[
            ("DO","Я уже смотрю на дерево.","Впереди трава. Дерево слева."),
            ("LEFT","Повернусь к дереву, затем срублю.","Агент смотрит на дерево."),
            ("UP","Нужно повернуть к камню.","Дерево осталось несрубленным."),
            ("UP","На севере дерево. Подойду ближе.","Перед агентом другое дерево."),
            ("DO","Дерево прямо передо мной.","Получена первая древесина.")]),
    ]:
        states = json.loads((out/f"{stem}-20949.json").read_text())
        with gzip.open(f"artifacts/runs/{folder}/episodes/seed_20949.json.gz") as f:
            steps = json.load(f)["steps"]
        assert [x["executed_action"] for x in steps[:5]] == [m[0] for m in moves]
        panels = []
        world = {}
        for turn,(action,reason,result) in enumerate(moves,1):
            for after in (0,1):
                state = states[turn-1+after]
                panel = Image.new("RGB",(560,642),"#102437")
                draw = ImageDraw.Draw(panel)
                label(24,36,title,28,"white",True)
                label(532,36,f"Ход {turn} / 5",23,"#adcbe7",False,"rm")
                board = Image.new("RGB",(570,676),"#102437")
                draw_board(ImageDraw.Draw(board),state,world,state["position"][1]-5,state["position"][0]-4,False,False)
                panel.paste(board.crop((25,88,465,448)),(60,77))
                label(25,470,reason,25,"#ff9997" if stem=="hnet" and turn==1 else "white",True)
                label(25,530,action,27,"#ffdc7f",True)
                label(530,530,f"Древесина   {state['inventory']['wood']}",22,"#8de1c4",True,"rm")
                label(25,596,result if after else "До действия",23,"#c0d8f1")
                panels.append(panel)
        clips.append(panels)
    frames=[]
    for pair in zip(*clips):
        frame=Image.new("RGB",(1130,642),"#eef2f7")
        for j,panel in enumerate(pair):
            frame.paste(panel,(j*570,0))
        frames.append(frame)
    frames[0].save(out/"reasoning-20949.gif",save_all=True,append_images=frames[1:],
                   duration=[1800,2200]*5,loop=0)


def render_plant():
    global draw
    states = json.loads((out/"plant-20449.json").read_text())
    with gzip.open("artifacts/runs/dataset_gptoss/episodes/seed_20449.json.gz") as f:
        steps = json.load(f)["steps"]
    assert steps[32]["executed_action"] == "PLACE_PLANT"
    assert states[5]["tiles"][4][6] == "GRASS" and states[6]["tiles"][4][6] == "PLANT"
    assert [s["inventory"]["sapling"] for s in states[5:7]] == [1,0]
    captions = ["Перед сбором древесины", "Получена древесина", "Шаг влево",
                "Агент смотрит на запад", "Верстак установлен", "Трава перед агентом",
                "На траве появился росток", "Агент идёт на север", "Пропуск хода",
                "Пропуск хода", "Агент идёт на запад"]
    frames = []
    for i, state in enumerate(states):
        turn = i+27
        image = Image.new("RGB",(880,536),"#102437")
        draw = ImageDraw.Draw(image)
        label(25,40,"GPT-OSS-20B   /   Добыть железо",27,"white",True)
        label(850,40,"Карта 20449",22,"#adcbe7",False,"rm")
        draw_board(draw,state,{},16,21,False,False)
        if i >= 6:
            draw.rounded_rectangle((264,247,305,288),4,outline="#fff5a2",width=3)
        label(582,112,f"ХОД   {turn}",21,"#a3c4de",True)
        label(582,159,steps[turn-1]["executed_action"] if i else "До посадки",26,"#ffde82",True)
        for j,(k,title) in enumerate([("sapling","Саженцы"),("wood","Древесина"),("iron","Железо")]):
            label(582,228+42*j,title,21,"white")
            label(848,228+42*j,str(state["inventory"][k]),23,"#8de1c4",True,"rm")
        if i>=6:
            label(582,391,"PLANT",23,"#ffde82",True)
            label(582,426,"Древесины не даёт",21,"#ffaba2")
        label(25,484,captions[i],24,"white",True)
        frames.append(image)
    frames[0].save(out/"plant-20449.gif",save_all=True,append_images=frames[1:],
                   duration=[1000,900,450,650,1200,1550,3700,850,550,550,1400],loop=0)


render_plant()

compare_openings()


for seed,total in [(20949,40),(20929,191),(30012,150),(30029,239)]:
    qwen = seed in (30012,30029)
    failed = seed == 30029
    folder = "zero_shot" if qwen else "compare_test_hybrid_post"
    stem = {20949:"map",20929:"zombie-map",30012:"qwen-stone",30029:"qwen-iron"}[seed]
    zombie = seed==20929
    left,top = 17,15
    with gzip.open(f"artifacts/runs/{folder}/episodes/seed_{seed}.json.gz") as f:
        run = json.load(f)
    assert run["goal_success"] == (not failed) and run["n_steps"] == total
    names = ["Древесина", "Верстак", "Деревянная кирка", "Камень", "Каменная кирка", "Железо"]
    if zombie:
        names[5:5] = ["Уголь", "Победа над зомби"]
    events = [(i, s["new_achievements"][0]) for i, s in enumerate(run["steps"], 1) if s["new_achievements"]]
    expected = ["COLLECT_WOOD","PLACE_TABLE","MAKE_WOOD_PICKAXE","COLLECT_STONE","MAKE_STONE_PICKAXE"]
    if zombie:
        expected.extend(["COLLECT_COAL","DEFEAT_ZOMBIE"])
    expected.append("COLLECT_IRON")
    if qwen:
        limit = 1 if failed else 4
        expected, names = expected[:limit], names[:limit]
    assert [k for i,k in events] == expected
    assert sorted(expected) == sorted(run["achievements"])
    states = json.loads((out/f"{stem}.json").read_text())
    assert len(states)==total+1
    if failed:
        assert all(step["executed_action"]=="DO" for step in run["steps"][120:])
        assert all(not f["inventory"]["pickaxe"] for f in states[120:])
    else:
        assert states[-1]["inventory"]["stone" if qwen else "iron"]==1
    frames, durations, world = [], [], {}
    for i,state in enumerate(states):
        image=Image.new("RGB",(850,676),"#102437")
        draw=ImageDraw.Draw(image)
        left,top = draw_board(draw,state,world,left,top,zombie or qwen,i==total and not failed)
        label(25,42,"Добыча камня" if seed==30012 else "Добыча железа",31,"white",True)
        label(825,42,f"Карта {seed}    /    " + ("Qwen3-8B" if qwen else "Гибрид после PPO"),20,"#b4cbe0",False,"rm")
        label(567,112,f"ХОД   {i:02} / {total}",19,"#a3c4de",True)
        label(567,158,run["steps"][i-1]["executed_action"] if i else "СТАРТ",20,"#ffde82",True)
        inv=state["inventory"]
        for j,(k,title) in enumerate([("wood","Дерево"),("stone","Камень"),("iron","Железо")]):
            label(567,227+36*j,title,21,"white")
            label(818,227+36*j,str(inv[k]),22,"#72e9be",True,"rm")
        label(567,344,["Без кирки","Деревянная кирка","Каменная кирка"][inv["pickaxe"]],21,"#ffde82",True)
        for j,((t,_),name) in enumerate(zip(events,names)):
            label(567,(391+j*35 if zombie else 418+j*40),f"{t:02}" if i>=t else "—",18,"#9cb6cf")
            label(610,(391+j*35 if zombie else 418+j*40),name,19,"#70f2c0" if i>=t else "#9cb6cf",i>=t)
        if zombie and i==136:
            draw.rounded_rectangle((123,100,447,156),12,ink)
            label(285,128,"Зомби побеждён",28,"#70f2c0",True,"mm")
        if failed and i>=121:
            label(567,500,f"DO подряд   × {i-120}",23,"#ff928e",True)
            label(567,542,"Нужна каменная кирка",19,"#ff928e")
        if i==total:
            draw.rounded_rectangle((131,339,429,395),12,ink)
            label(280,367,"Гибель агента" if failed else "Камень добыт!" if qwen else " Железо добыто! ",29,"#ff928e" if failed else "white",True,"mm")
        if qwen:
            image = image.quantize(colors=128)
            durations.append(3000 if i==total else 850 if i in dict(events) or i in (0,121,126,total-1) else 70 if failed and i>121 else 100)
            frames.append(image)
            continue
        frames.append(image)
        if zombie:
            durations.append(3000 if i==total else 1800 if i==136 else 800 if i in dict(events) or i in (0,190) else 360 if 125<=i<=137 else 100)
            continue
        durations.append(3000 if i==total else 950 if i in [0,39] or i in dict(events) else 320)
    frames[0].save(out/(f"{stem}.gif" if qwen else "zombie-iron.gif" if zombie else "iron.gif"), save_all=True, append_images=frames[1:], duration=durations, loop=0)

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

for zoom in (False, True):
    image = Image.new("RGB", (1100, 850), "white")
    draw = ImageDraw.Draw(image)
    label(40,40,"PPO   /   циклы 3–14 после прогрева критика" if zoom else "PPO   /   обучение на демонстрациях GPT-OSS",30,ink,True)
    label(40,82,"Увеличенный масштаб Y   •   доля побед 50–80 %   •   награда 0,006–0,014" if zoom else "Заливка — прогрев критика. Одна точка соответствует 16 384 новым игровым ходам.",20)
    for j,(model,title,color) in enumerate([("gpt2","GPT-2",blue),("hybrid","Гибрид",teal)]):
        folder = Path("logs/ppo/compare_ppo_"+model)
        rows = [json.loads(l) for l in (folder/"updates.jsonl").read_text().splitlines()]
        x0=90+530*j
        label(x0,135,title,26,color,True)
        for k,(key,cap,axis) in enumerate([("upd_success","Доля побед за цикл, %","Цикл PPO"),
                                         ("mean_reward","Средняя награда за ход","Суммарные игровые шаги, тыс.")]):
            top=210+340*k
            label(x0,top-34,cap,20,ink,True)
            low, high = ([(.50,.80),(.006,.014)] if zoom else [(0,1),(0,.016)])[k]
            if not zoom:
                draw.rectangle((x0,top,x0+48,top+200),"#eef2f7")
            for n in range(7 if zoom and not k else 5):
                fraction=n/(6 if zoom and not k else 4)
                value=low+fraction*(high-low)
                y=top+200-200*fraction
                draw.line((x0,y,x0+416,y),"#d7e1eb",2)
                label(x0-10,y,f"{value*100:g}" if not k else f"{value:.3f}".replace(".",","),17,ink,False,"rm")
            pts=[]
            for i,r in enumerate(rows):
                assert r["env_steps"]==16384*(i+1)
                if zoom and i<2:
                    continue
                x=x0+round((i-2)*416/11) if zoom else x0+i*32
                pts.append((x,top+200-200*(r[key]-low)/(high-low)))
                if not k or i%2==0 or i==13:
                    label(x,top+220,str(round(r["env_steps"]/1000) if k else i+1),16,ink,False,"mm")
            draw.line(pts,color,4)
            for x,y in pts:
                draw.ellipse((x-5,y-5,x+5,y+5),color)
            label(x0+208,top+260,axis,19,ink,False,"mm")
    image.save(out/("ppo-detail.png" if zoom else "ppo-progress.png"))
