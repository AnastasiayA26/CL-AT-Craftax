import json
from html import escape
from pathlib import Path
from statistics import mean


ROOT = Path(__file__).resolve().parents[1]
INK = "#162339"
MUTED = "#506279"
WIDTH = 1040


def txt(x, y, value, size=17, color=INK, bold=False, align="start"):
    return (
        f'<text x="{x:g}" y="{y:g}" text-anchor="{align}" font-size="{size}" '
        f'font-weight="{700 if bold else 400}" fill="{color}">{escape(str(value))}</text>'
    )


def center(y, label, size=16, color=MUTED, bold=False):
    return txt(WIDTH / 2, y, label, size, color, bold, "middle")


def box(x, y, w, h, color):
    return f'<rect x="{x:g}" y="{y:g}" width="{w:.3f}" height="{h:g}" fill="{color}"/>'


def line(x1, y1, x2, y2, color=INK, width=1.3, dash=""):
    pattern = f' stroke-dasharray="{dash}"' if dash else ""
    return (
        f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" '
        f'stroke="{color}" stroke-width="{width}"{pattern}/>'
    )


colors=["#d93935","#175ac6","#00846d","#8745b2"]
styles=["","9 5","3 4","12 4 3 4"]
def read(name):
    return [json.loads(s) for s in (ROOT/'logs'/name).read_text().splitlines()]

def draw(path,teacher,title,labels,charts,notes,axis):
    a=[]
    def stroke(x,y,u,v,i):
        return line(x,y,u,v,colors[i],2.8,styles[i])
    a.extend([box(44,34,6,65,colors[0]),txt(68,50,'CRAFTAX    /    '+teacher,16,MUTED,True),txt(67,94,title,34,INK,True)])
    for i,label in enumerate(labels):
        x=[48,246,430,635][i] if len(labels)==4 else [48,373][i]
        a.extend([stroke(x,141,x+44,141,i),txt(x+55,147,label,18,INK,True)])
    for j,(name,series,lo,hi,split,best) in enumerate(charts):
        y=234+326*j
        a.extend([line(44,y-60,996,y-60,"#d4dce6"),txt(46,y-21,name,22,INK,True)])
        n=max(map(len,series))
        X=lambda k: 118+856*k/(n-1)
        Y=lambda v:y+202*(hi-v)/(hi-lo)
        for t in range(5):
            v=lo+(hi-lo)*t/4
            s=f"{v:.5f}".rstrip('0').rstrip('.').replace('.',',')
            a.extend([line(118,Y(v),974,Y(v),"#a6b5c6" if abs(v)<1e-8 else "#d7dfe9",1.3,"" if abs(v)<1e-8 else "4 4"),txt(103,Y(v)+5,s,16,MUTED,False,'end')])
        for k in range(n):
            if n<=16 or k==0 or k%2:
                a.append(txt(X(k),y+226,k+1,15,MUTED,False,'middle'))
        a.append(txt(546,y+251,axis,16,MUTED,True,'middle'))
        if split:
            x=X(split-.5)
            a.append(line(x,y,x,y+202,"#79879a",1.6,"6 5"))
        for i,vals in enumerate(series):
            pts=[]
            for k,v in enumerate(vals):
                if v is None:
                    assert not pts
                    continue
                assert lo<=v<=hi,(name,v)
                pts.append(f'{X(k):.2f},{Y(v):.2f}')
            dash=styles[i] or 'none'
            a.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{colors[i]}" stroke-width="2.8" stroke-dasharray="{dash}" stroke-linejoin="round"/>')
            for k,v in enumerate(vals):
                if v is None: continue
                r=5 if i==1 and k in best else 2.4
                fill='white' if r==5 else colors[i]
                a.append(f'<circle cx="{X(k)}" cy="{Y(v)}" r="{r}" fill="{fill}" stroke="{colors[i]}" stroke-width="1.7"/>')
    y=180+326*len(charts)
    h=y+32*len(notes)+28
    a.append(box(44,y,952,h-y-12,"#f1f5fa"))
    for i,s in enumerate(notes): a.append(txt(62,y+28+30*i,s,17,MUTED))
    dest=ROOT/'results'/'curves'/path
    dest.parent.mkdir(parents=True,exist_ok=True)
    description = ". ".join([
        f"По горизонтали — {axis.lower()}",
        "Показатели — " + ", ".join(chart[0] for chart in charts),
        "Линии — " + ", ".join(labels),
        " ".join(notes),
    ])
    dest.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="{h}" viewBox="0 0 1040 {h}" font-family="Arial, Helvetica, sans-serif"><title>{title} · {teacher}</title><desc>{escape(description)}</desc>'+box(0,0,1040,h,'white')+'\n'.join(a)+'</svg>')

def main():
    for q in (False,True):
        teacher='Qwen3-8B' if q else 'GPT-OSS'
        slug='qwen' if q else 'gpt-oss'
        charts=[]
        models=[('GPT-2',['gpt2_v2']),('H-Net',['hnet_v2','hnet_v2s2']),('Гибрид',['hybrid_v2','hybrid_v2s2'])] if q else [('GPT-2',['gpt2_f','gpt2_f_s2']),('Гибрид',['hybrid_f_grid','hybrid_f_s2'])]
        for model,keys in models:
            train,val,best=[],[],[]
            for key in keys:
                rows=read('pretraining/'+key+'.jsonl')
                train.extend(mean(r['resp_ce'] for r in rows if r.get('epoch')==e) for e in range(8))
                v=[r['val']['resp_ce'] for r in rows if 'val' in r]
                assert len(v)==8
                best.append(len(val)+v.index(min(v)))
                val.extend(v)
            g=model=='GPT-2'
            charts.append((model+'   /   Ошибка на '+('BPE-токен' if g else 'байт'),[train,val],0,1.2 if g else .5,8 if len(keys)>1 else None,best))
        draw('pretraining/'+('qwen' if q else 'loss')+'.svg',teacher,'Предобучение на демонстрациях',['Train · обучение','Validation · валидация'],charts,['Пунктир по вертикали разделяет этапы обучения. Кружком отмечен минимум валидации на каждом этапе.','Train — среднее по записанным батчам. Validation измерена в конце эпохи.'],'Эпоха')
        runs=[read('ppo/'+('hnet_f_ppo' if not q and m=='hnet' else ('ppo5_' if q else 'compare_ppo_')+m)+'/updates.jsonl') for m in ['gpt2','hnet','hybrid','hybrid_ratio']]
        split=4 if q else 2
        for run in runs:
            assert all(r['update']==k and r['warmup']==(k<=split) for k,r in enumerate(run,1))
        charts=[]
        for label,key,lo,hi in [('Средняя награда за шаг','mean_reward',0,.06 if q else .016),('Ошибка критика · Value loss','vf' if q else 'critic_loss',0,.36 if q else .08),('Потери политики · Policy loss','pg',-.04,.04),('Энтропия политики · Entropy','ent',0,.32 if q else .64)]:
            charts.append((label,[[r[key] for r in run] for run in runs],lo,hi,split,[]))
        notes=['Вертикальный пунктир отмечает конец прогрева. Одно обновление охватывает '+('1 024 шага.' if q else '16 384 шага.')]
        if not q: notes.append('Для H-Net записано 7 обновлений. Потери политики и энтропия доступны с третьего обновления.')
        reward_notes=notes[:1]+([] if q else ['Для H-Net записано 7 обновлений, для остальных моделей — 14.'])
        draw('ppo/reward-'+slug+'.svg',teacher,'Средняя награда за шаг · PPO',['GPT-2','H-Net','Гибрид','Гибрид + ratio loss'],[('Награда за ход · среднее по всем средам',*charts[0][1:])],reward_notes,'Обновление PPO')
        if q:
            notes.append('Первые 4 обновления обучалась только голова ценности. Метрики политики в этот период справочные.')
        else:
            notes.append('Ошибка отдельного критика взята из critic_loss. Прогрев включён.')
        draw('ppo/'+slug+'.svg',teacher,'Обучение с подкреплением · PPO',['GPT-2','H-Net','Гибрид','Гибрид + ratio loss'],charts,notes,'Обновление PPO')
        if not q:
            charts=[(label,[[None if key=='bpc' and r['warmup'] else r[key] for r in run] for run in runs[2:]],lo,hi,2,[]) for label,key,lo,hi in [('Критик · Объяснённая дисперсия','ev',0,.8),('Средний размер чанка · Байт на чанк','bpc',3.17,3.25)]]
            draw('ppo/diagnostics.svg',teacher,'Диагностика гибрида · PPO',['Обычный PPO','PPO с ratio loss'],charts,notes[:1]+['Размер чанка измерялся с третьего обновления.'],'Обновление PPO')


if __name__ == "__main__":
    main()
