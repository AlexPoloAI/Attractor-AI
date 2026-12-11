"""Attractor 4.4 — локальный интерфейс обратной связи и запуска GPU."""
from pathlib import Path
import csv
import json
import os
import math
import hashlib
import base64
from html import escape
import sys
import subprocess
from datetime import datetime, timezone
from io import BytesIO
from functools import lru_cache
from PIL import Image, ImageOps

PIPELINES = {
    'P3': ('07_results_CLIP', 'clip_inference_cache_full.json', 'CLIP Contrastive'),
    'P6': ('10_results_META_FAST', 'meta_fast_cache_full.json', 'Multi-Interest'),
    'P8': ('12_results_SCENE_OBJECTS', 'scene_objects_cache_full.json', 'Elements'),
}

def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))

def locate_project():
    env = os.environ.get('ATTRACTOR_PROJECT_ROOT')
    candidates = [Path(env)] if env else [Path(__file__).resolve().parent, *Path(__file__).resolve().parents, Path.cwd(), Path.home()/'OneDrive'/'Documents'/'Attractor_Project']
    for p in candidates:
        if (p/'data'/'03_persons_pics').is_dir() and (p/'notebooks').is_dir():
            return p.resolve()
    raise FileNotFoundError('Local project not found.')

def group(name):
    return Path(name).stem.casefold().rsplit('_crop_',1)[0]

def safe_name(name):
    if not isinstance(name,str) or not name or Path(name).name != name or '/' in name or '\\' in name or name in {'.','..'}:
        raise ValueError('Invalid local filename in manifest')
    return name

def load_run(project):
    root=project/'data'/'27_interactive_showcase'
    pointer=root/'latest_run_v43.txt'
    # До первого нового прогона допускается просмотр завершённого чистого v4.2.
    if not pointer.is_file():
        root=project/'data'/'26_clean_showcase'
        pointer=root/'latest_run_v42.txt'
    if not pointer.is_file(): raise FileNotFoundError('No completed run. Use Processing to run GPU analysis.')
    run_id=pointer.read_text(encoding='utf-8').strip()
    if not run_id.startswith('run_'): raise ValueError('Invalid completed run pointer')
    run=root/'runs'/safe_name(run_id)
    inventory={}
    for x in load_json(run/'crop_manifest.json')['crops']:
        name=safe_name(x['filename']); key=name.casefold(); image=run/'04_tmp_crops'/name
        if key in inventory or not image.is_file(): raise ValueError('Missing or duplicate crop')
        if hashlib.sha256(image.read_bytes()).hexdigest()!=x['sha256']: raise ValueError('Crop has changed since ranking')
        inventory[key]=image
    if not inventory: raise ValueError('Empty crop manifest')
    rankings={}
    for pid,(folder,filename,_) in PIPELINES.items():
        rows=load_json(run/folder/filename); keys=[safe_name(x['filename']).casefold() for x in rows]
        scores=[float(x['score']) for x in rows]
        if len(keys)!=len(set(keys)) or set(keys)!=set(inventory) or not all(map(math.isfinite,scores)) or any(a<b for a,b in zip(scores,scores[1:])):
            raise ValueError(f'Incomplete or invalid {pid} ranking')
        rankings[pid]=rows
    source=load_json(run/'source_manifest.json')
    control={group(x) for x in source.get('reference_overlap_sources',[])}|{'test0fromtastefolder'}
    truth=run/'17_evaluation'/'ground_truth.csv'
    if truth.is_file():
        with truth.open(encoding='utf-8-sig',newline='') as f:
            control|={r['source_group'] for r in csv.DictReader(f) if r['label']=='control'}
    reports=sorted((run/'17_evaluation'/'runs').glob('eval_*/evaluation_report.json'),reverse=True)
    report=load_json(reports[0]) if reports else {}
    explanation={}
    profile=[]
    if reports:
        p=reports[0].parent/'explanations_en_ru.json'
        if p.is_file():
            data=load_json(p)
            # Разные версии ноутбука используют разные необязательные ключи; числовые компоненты доступны отдельно.
            items=data.get('rankings',data.get('candidate_explanations',data.get('explanations',[])))
            if isinstance(items,list):
                explanation={(x.get('pipeline'),str(x.get('filename','')).casefold()):x for x in items if isinstance(x,dict)}
        p=reports[0].parent/'profile_features_en_ru.csv'
        if p.is_file():
            with p.open(encoding='utf-8-sig',newline='') as f: profile=list(csv.DictReader(f))
    benchmark=load_json(run/'benchmark_v42_all.json')
    return run,inventory,rankings,control,report,benchmark,explanation,profile

def visible_rows(rows,control,include_control,subset):
    def matches(name):
        g=group(name)
        return subset=='all' or (g.startswith(('ng','nb')) if subset=='ng' else g.startswith(subset))
    return [(i,x) for i,x in enumerate(rows,1) if (include_control or group(x['filename']) not in control) and matches(x['filename'])]

# Формируем уменьшенную копию на сервере: исходные байты и метаданные в браузер не передаются.
THUMB_SIZE = 128

@lru_cache(maxsize=512)
def thumbnail_jpeg(path, mtime_ns, file_size):
    with Image.open(path) as original:
        image = ImageOps.exif_transpose(original).convert('RGB')
        image.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.Resampling.LANCZOS)
        # Фиксированная квадратная область без обрезания содержания и без увеличения мелких кропов.
        canvas = Image.new('RGB', (THUMB_SIZE, THUMB_SIZE), (32, 36, 44))
        canvas.paste(image, ((THUMB_SIZE-image.width)//2, (THUMB_SIZE-image.height)//2))
        out = BytesIO()
        canvas.save(out, format='JPEG', quality=72, optimize=True)
        return out.getvalue()


def thumbnail_html(path):
    # Передаём только JPEG-миниатюру, а не путь к оригиналу; нет ссылки для открытия исходника.
    stat = path.stat()
    data = base64.b64encode(thumbnail_jpeg(str(path), stat.st_mtime_ns, stat.st_size)).decode('ascii')
    return (f'<div style="max-width:128px;margin:0 auto;">'
            f'<img src="data:image/jpeg;base64,{data}" alt="Ranked image preview" '
            'width="128" height="128" style="display:block;width:100%;height:auto;'
            'aspect-ratio:1/1;object-fit:contain;border-radius:7px;" draggable="false"></div>')

# Метки компонентов на английском; значения остаются исходными, без пересчёта баллов.
COMPONENT_NAMES = {
    'base_score': 'Base score', 'pos_sim': 'Positive score / similarity',
    'neg_penalty': 'Negative-profile term (before weight)',
    'syn_penalty': 'Synthetic-prompt term (before weight)',
    'cluster_id': 'Archetype ID', 'cluster_similarity': 'Cluster similarity',
    'top3_similarity': 'Top-3 reference similarity', 'style_text_similarity': 'Style text similarity',
    'interaction_term': 'Interaction term', 'element_score': 'Element score',
    'scene_object_bonus': 'Scene object bonus', 'face_score': 'Upper-crop score',
    'body_score': 'Subject-crop score', 'dino_score': 'DINOv2 score',
    'subject_stream': 'Subject stream', 'context_stream': 'Context stream',
    'teacher_rerank_score': 'Teacher rerank score',
}


def component_rows(raw, explanation):
    # Объединяем сохранённые компоненты и пояснения без повторяющихся строк.
    values = {}
    for k, label in COMPONENT_NAMES.items():
        v = raw.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            values[k] = (label, v)
    for c in explanation.get('cached_components', []):
        if not isinstance(c, dict):
            continue
        k = c.get('field'); v = c.get('value')
        if k in COMPONENT_NAMES and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            values.setdefault(k, (COMPONENT_NAMES[k], v))
    return list(values.values())


def english_profile(rows):
    # Исключаем русские поля из отображения; двуязычные файлы на диске остаются неизменными.
    columns = {'category_en':'Category', 'feature_en':'Feature', 'profile_count':'Reference matches',
               'profile_total':'Total references', 'profile_fraction':'Reference fraction'}
    return [{label:r.get(k,'') for k,label in columns.items()} for r in rows]


# Папки профилей и локальный журнал обратной связи. Исходные файлы не удаляются.
DESTINATIONS = {'like':'01_my_taste_profiles','dislike':'00_negative_taste_profiles',
                'bad_crop':'00_technical_negative_profiles','candidate':'03_persons_pics'}
ACTIONS = {'like':'Like','dislike':'Dislike','bad_crop':'Bad crop','skip':'Skip'}
EXTENSIONS = {'.jpg','.jpeg','.png'}
NOTEBOOK_NAME = 'attractor_main_V4.4_FINAL.ipynb'


def feedback_path(project):
    return project/'data'/'27_user_feedback'/'feedback.json'


def load_feedback(project):
    path=feedback_path(project)
    return load_json(path) if path.is_file() else {'version':1,'items':{}}


def save_feedback(project,state):
    path=feedback_path(project); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(path)


def file_digest(data):
    return hashlib.sha256(data).hexdigest()


def feedback_key(entry):
    return entry.get('source_sha256','')+':'+entry['sha256']


def stage_feedback(project,run,entry,action):
    if action not in ACTIONS: raise ValueError('Invalid feedback action.')
    name=safe_name(entry['filename'])
    state=load_feedback(project); key=feedback_key(entry)
    old=state['items'].get(key)
    if old and old.get('applied') and old['action']!='skip': raise ValueError('Feedback already applied; existing references are not overwritten.')
    state['items'][key]={'action':action,'applied':False,'filename':name,'run_id':run.name,
        'run_collection':run.parent.parent.name,'sha256':entry['sha256'],'source_sha256':entry.get('source_sha256',''),
        'source_group':group(name),'updated_utc':datetime.now(timezone.utc).isoformat()}
    save_feedback(project,state)


def undo_pending(project,key):
    state=load_feedback(project)
    if key in state['items'] and (not state['items'][key].get('applied') or state['items'][key]['action']=='skip'):
        del state['items'][key]; save_feedback(project,state)


def local_images(folder):
    return [p for p in folder.iterdir() if p.is_file() and p.suffix.casefold() in EXTENSIONS] if folder.is_dir() else []


def profile_hashes(project):
    hashes={}
    for action in ('like','dislike','bad_crop'):
        for p in local_images(project/'data'/DESTINATIONS[action]):
            h=file_digest(p.read_bytes()); hashes.setdefault(h,set()).add(action)
    return hashes


def validate_image_bytes(data):
    # Проверяем формат и разумный размер до записи. Пользовательские имена не используются как пути.
    if not data or len(data)>30*1024*1024: raise ValueError('Image must be between 1 byte and 30 MB.')
    with Image.open(BytesIO(data)) as im:
        if im.format not in ('JPEG','PNG','WEBP'): raise ValueError('Only JPEG, PNG and WEBP are supported.')
        if im.width*im.height>40_000_000: raise ValueError('Image exceeds 40 megapixels.')
        fmt=im.format; im.verify()
    return fmt


def write_reference(project,action,data,suffix):
    # Запись по хешу не перезаписывает пользовательский файл и не создаёт повторного эталона.
    h=file_digest(data); folder=project/'data'/DESTINATIONS[action]; folder.mkdir(parents=True,exist_ok=True)
    filename=('import_' if action=='candidate' else 'reference_')+h+suffix
    path=folder/filename
    if not path.exists():
        tmp=path.with_suffix('.tmp'); tmp.write_bytes(data); tmp.replace(path)
    elif file_digest(path.read_bytes())!=h: raise ValueError('Destination content conflict.')
    return path


def apply_feedback(project, only_key=None):
    # Сначала проверяем весь пакет, затем копируем оригинальные байты кропов, а не миниатюры.
    state=load_feedback(project); pending=[r for k,r in state['items'].items() if not r.get('applied') and (only_key is None or k==only_key)]
    hashes=profile_hashes(project); plan=[]
    for r in pending:
        action=r['action']
        if action=='skip': plan.append((r,None,None)); continue
        collection=r['run_collection']
        if collection not in ('26_clean_showcase','27_interactive_showcase'): raise ValueError('Invalid run collection.')
        run=project/'data'/collection/'runs'/safe_name(r['run_id'])
        name=safe_name(r['filename'])
        manifest=load_json(run/'crop_manifest.json')['crops']
        entry=next((x for x in manifest if x['filename']==name and x['sha256']==r['sha256']),None)
        if entry is None or feedback_key(entry)!=feedback_key(r): raise ValueError('Feedback no longer matches crop manifest.')
        data=(run/'04_tmp_crops'/name).read_bytes()
        if file_digest(data)!=r['sha256']: raise ValueError('Selected crop changed.')
        fmt=validate_image_bytes(data)
        if fmt not in ('JPEG','PNG'): raise ValueError('Unsupported saved crop format.')
        existing=hashes.get(r['sha256'],set())
        if existing-{action}: raise ValueError('Conflicting reference label. Resolve the profile conflict before applying.')
        plan.append((r,None if existing else data,'.png' if fmt=='PNG' else '.jpg'))
        hashes.setdefault(r['sha256'],set()).add(action)
    for r,data,suffix in plan:
        if data is not None: write_reference(project,r['action'],data,suffix)
        r['applied']=True
    save_feedback(project,state)
    return len(plan)


def import_image(project,action,data):
    # WEBP преобразуется в PNG, остальные форматы сохраняются без потери исходных байтов.
    fmt=validate_image_bytes(data)
    if fmt=='WEBP':
        with Image.open(BytesIO(data)) as im:
            out=BytesIO(); ImageOps.exif_transpose(im).convert('RGB').save(out,'PNG'); data=out.getvalue()
        fmt='PNG'
    h=file_digest(data)
    if action!='candidate':
        existing=profile_hashes(project).get(h,set())
        if existing-{action}: raise ValueError('Image already belongs to a different reference profile.')
        if existing: return False
    elif any(file_digest(p.read_bytes())==h for p in local_images(project/'data'/DESTINATIONS[action])): return False
    write_reference(project,action,data,'.png' if fmt=='PNG' else '.jpg'); return True


def run_notebook(project,weight,clusters):
    # Используем тот же интерпретатор Python, что запустил Streamlit; не создаём вторую среду Conda.
    notebook=project/'notebooks'/NOTEBOOK_NAME
    if not notebook.is_file(): raise FileNotFoundError('Place the v4.4 notebook next to the application.')
    log=project/'data'/'27_user_feedback'/'last_gpu_run.log'; log.parent.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy(); env.update(ATTRACTOR_UI_RUN='1',ATTRACTOR_PROJECT_ROOT=str(project),ATTRACTOR_LAMBDA=str(weight),ATTRACTOR_K=str(clusters),PYTHONIOENCODING='utf-8')
    pointer=project/'data'/'27_interactive_showcase'/'latest_run_v43.txt'
    old=pointer.read_text(encoding='utf-8').strip() if pointer.is_file() else None
    with log.open('w',encoding='utf-8') as f:
        result=subprocess.run([sys.executable,str(Path(__file__).resolve()),'--run-engine',str(notebook)],cwd=str(notebook.parent),env=env,stdout=f,stderr=subprocess.STDOUT,check=False)
    new=pointer.read_text(encoding='utf-8').strip() if pointer.is_file() else None
    if result.returncode or not new or new==old: raise RuntimeError('GPU run did not complete. See the local GPU log.')
    return new


def engine_entry(notebook):
    # Исполняем обычные Python-ячейки в едином пространстве имён; интерактивные виджеты отключены настройками.
    obj=load_json(Path(notebook)); ns={'__name__':'__main__'}
    for i,c in enumerate(obj['cells']):
        if c['cell_type']=='code':
            print(f'Executing notebook cell {i}',flush=True)
            source=c['source']; source=''.join(source) if isinstance(source,list) else source
            exec(compile(source,f'{Path(notebook).name}:cell_{i}','exec'),ns)


def main():
    import streamlit as st
    st.set_page_config(page_title='Attractor 4.4',layout='wide',initial_sidebar_state='expanded')
    st.markdown('''<style>
    .block-container {padding-top:2.2rem;padding-bottom:1rem;max-width:2200px;}
    div[data-testid="stHorizontalBlock"] {gap:.4rem;}
    div[data-testid="stExpander"] p {font-size:.75rem;line-height:1.18;margin-bottom:.22rem;}
    div[data-testid="stButton"] button {font-size:.85rem;padding:.12rem .2rem;min-height:1.9rem;}
    .at-rank {font-size:.82rem;font-weight:650;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;text-align:center;height:1.5rem;line-height:1.5rem;}
    .at-status {font-size:.72rem;text-align:center;height:1.3rem;line-height:1.3rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
    .at-name {font-size:.68rem;height:1.3rem;line-height:1.3rem;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;}
    .at-scores {font-size:.71rem;line-height:1.32; font-variant-numeric:tabular-nums;}
    .at-score-line {display:flex;justify-content:space-between;gap:2px;white-space:nowrap;}
    .at-score-line span:first-child {overflow:hidden;text-overflow:ellipsis;}
    .at-score-line b {flex:none;}
    div[data-testid="stExpander"] summary {font-size:.75rem;min-height:2rem;}

    </style>''',unsafe_allow_html=True)
    st.title('ATTRACTOR 4.4')
    st.caption('Local visual ranking | Human feedback | GPU processing')
    try: project=locate_project(); state=load_feedback(project)
    except (OSError,ValueError,KeyError): st.error('Unable to open the local project.'); st.stop()
    if st.session_state.get('notice'): st.success(st.session_state.pop('notice'))
    if st.session_state.get('failure'): st.error(st.session_state.pop('failure'))
    st.sidebar.header('Display controls')
    pid=st.sidebar.selectbox('Ranking engine',list(PIPELINES),format_func=lambda p:f'{p} — {PIPELINES[p][2]}')
    top=st.sidebar.select_slider('Top K',options=[5,10,20,30,50,100,200,500],value=20)
    start_rank=st.sidebar.number_input('Start at raw rank',min_value=1,value=1,step=1)
    query=st.sidebar.text_input('Find by local filename',placeholder='e.g. NB_Generated_Image_04').strip().casefold()
    columns=st.sidebar.slider('Cards per row',3,8,6)
    auto_save=st.sidebar.checkbox('Auto-save feedback',value=True,help='Save each decision immediately. GPU analysis is always manual.')
    expand=st.sidebar.checkbox('Expand score components',value=True)
    include=st.sidebar.checkbox('Include known controls',value=False)
    subset=st.sidebar.selectbox('Post-ranking source filter',['all','test','ng'],format_func=lambda x:{'all':'All candidates','test':'TEST only','ng':'NG / NB only'}[x])
    show_names=st.sidebar.checkbox('Show local filenames',value=False)
    show_images=st.sidebar.checkbox('Show image previews',value=True)
    hide_reviewed=st.sidebar.checkbox('Hide reviewed images',value=False)
    pending_count=sum(not r.get('applied') for r in state['items'].values())
    st.sidebar.caption(f'Pending feedback: {pending_count}')
    st.sidebar.caption('128 × 128 JPEG previews only. Original files stay local. Previews can still be copied.')
    # Все вкладки доступны даже в новом проекте, в котором пока нет завершённого прогона.
    run=None
    try:
        run,inventory,rankings,control,report,bench,explanations,profile=load_run(project)
        manifest={x['filename'].casefold():x for x in load_json(run/'crop_manifest.json')['crops']}
        st.sidebar.caption(f'Run: {run.name}')
        a,b,c=st.columns(3); a.metric('Candidate crops',len(inventory)); b.metric('Completed engines',len(rankings)); c.metric('Verified crop labels',report.get('verified_labels','—'))
    except (OSError,ValueError,KeyError,TypeError):
        run=None
        st.info('No valid completed ranking available. Import images and run GPU analysis.')
    ranked,profiles,processing,evaluation,visual=st.tabs(['Ranked images','Profiles & feedback','Processing','Evaluation & timing','Visual profile'])
    with ranked:
        if run is not None:
            rows=visible_rows(rankings[pid],control,include,subset)
            # Поиск и начальный ранг изменяют только отображение, а не вычисленные баллы.
            if query:
                rows=[(rank,x) for rank,x in rows if query in x['filename'].casefold()]
            else:
                rows=[(rank,x) for rank,x in rows if rank>=start_rank]
            if hide_reviewed: rows=[(rank,x) for rank,x in rows if feedback_key(manifest[x['filename'].casefold()]) not in state['items']]
            st.caption(f'{len(rows)} eligible for display. Raw ranks and normalized scores are not probabilities. Ranking changes only after a new GPU run.')
            st.caption('👍 Like · 👎 Dislike · ⚠ Bad crop · ⏭ Skip · ↶ Undo pending or skipped review')
            st.caption('Any image may be reviewed. Source groups added to reference profiles are excluded from future independent target metrics.')
            if st.button(f'Apply pending feedback ({pending_count})',key='gallery_apply',disabled=not pending_count,type='primary'):
                try: st.session_state['notice']=f'Applied {apply_feedback(project)} decisions. Run GPU analysis to refresh rankings.'
                except (OSError,ValueError,KeyError) as e: st.session_state['failure']=str(e)
                st.rerun()
            if not rows: st.info('No matches. Reset the filename search, raw rank or display filters.')
            for start in range(0,min(top,len(rows)),columns):
                cols=st.columns(columns)
                for col,(rank,x) in zip(cols,rows[start:min(start+columns,top)]):
                    with col:
                        key=x['filename'].casefold(); entry=manifest[key]; fid=feedback_key(entry); decision=state['items'].get(fid)
                        if show_images:
                            try: st.markdown(thumbnail_html(inventory[key]),unsafe_allow_html=True)
                            except (OSError,ValueError): st.markdown('<div style="max-width:128px;aspect-ratio:1;margin:auto;background:#20242c;border-radius:7px;"></div>',unsafe_allow_html=True)
                        st.markdown(f'<div class="at-rank">#{rank} · {float(x["score"]):.1f}</div>',unsafe_allow_html=True)
                        if show_names: st.markdown(f'<div class="at-name" title="{escape(x["filename"],quote=True)}">{escape(x["filename"])}</div>',unsafe_allow_html=True)
                        applied=bool(decision and decision.get('applied') and decision['action']!='skip')
                        status=(ACTIONS[decision['action']]+(' · saved' if decision.get('applied') else ' · pending')) if decision else 'Ready'
                        color=('#22c55e' if decision and decision.get('applied') else '#eab308' if decision else 'inherit')
                        # Строка статуса и место кнопки отмены постоянны, независимо от оценки.
                        st.markdown(f'<div class="at-status" style="color:{color}">{escape(status)}</div>',unsafe_allow_html=True)
                        # Оценка хранится по хешу кропа, одинаково для всех трёх рейтингов.
                        icons={'like':'👍','dislike':'👎','bad_crop':'⚠','skip':'⏭'}
                        for pair in (('like','dislike'),('bad_crop','skip')):
                            for button_col,action in zip(st.columns(2),pair):
                                if button_col.button(icons[action],help=ACTIONS[action],key=f'{pid}:{key}:{action}',disabled=applied,use_container_width=True):
                                    try:
                                        stage_feedback(project,run,entry,action)
                                        if auto_save:
                                            apply_feedback(project,only_key=fid)
                                            st.session_state['notice']=f'{ACTIONS[action]} saved. Rankings are unchanged until the next GPU run.'
                                    except (OSError,ValueError,KeyError) as e: st.session_state['failure']=str(e)
                                    st.rerun()
                        if st.button('↶',help='Undo pending feedback or a skipped review',key=f'{pid}:{key}:undo',disabled=not decision or applied,use_container_width=True):
                            undo_pending(project,fid); st.rerun()
                        # Короткие метки не растягивают карточки; полное название доступно при наведении.
                        short={'Base score':'Base','Positive score / similarity':'Pos.','Negative-profile term (before weight)':'Neg.','Synthetic-prompt term (before weight)':'Syn.','Archetype ID':'Cluster','Cluster similarity':'Cl. sim.','Top-3 reference similarity':'Top3','Style text similarity':'Style','Interaction term':'Interact.','Element score':'Element','Scene object bonus':'Scene'}
                        with st.expander('Scores',expanded=expand):
                            parts=[]
                            for label,value in component_rows(x,explanations.get((pid,key),{})):
                                parts.append(f'<div class="at-score-line"><span title="{escape(label,quote=True)}">{escape(short.get(label,label))}</span><b>{value:.4g}</b></div>')
                            st.markdown('<div class="at-scores">'+''.join(parts)+'</div>',unsafe_allow_html=True)
        else: st.info('Run an analysis to display ranked candidates.')
    with profiles:
        st.subheader('Local reference profiles')
        cols=st.columns(4)
        for col,(action,label) in zip(cols,[('like','Positive'),('dislike','Negative'),('bad_crop','Technical negative'),('candidate','Candidates')]):
            col.metric(label,len(local_images(project/'data'/DESTINATIONS[action])))
        st.caption('Technical negatives are stored separately but use the existing negative-profile scoring. Manually imported negatives use the same preprocessing in both folders; reviewed crops are preserved. Skip records review only.')
        if run is not None and (run/'negative_preprocessing_audit.json').is_file():
            audit=load_json(run/'negative_preprocessing_audit.json')
            st.write('Last run: negative reference coverage')
            st.dataframe([{'Profile':role.title(),'Prepared':sum(r['role']==role for r in audit),'Embedded':sum(r['role']==role and r.get('embedded',False) for r in audit)} for role in ('semantic','technical')],hide_index=True)
        pending=[r for r in state['items'].values() if not r.get('applied')]
        st.write(f'Pending decisions: {len(pending)} | Applied decisions: {len(state["items"])-len(pending)}')
        st.dataframe([{'Action':ACTIONS[a],'Pending':sum(r['action']==a for r in pending)} for a in ACTIONS],hide_index=True)
        if st.button('Apply feedback',disabled=not pending,type='primary'):
            try: st.session_state['notice']=f'Applied {apply_feedback(project)} decisions. Run GPU analysis to refresh rankings.'
            except (OSError,ValueError,KeyError) as e: st.session_state['failure']=str(e)
            st.rerun()
        if st.button('Clear pending decisions',disabled=not pending):
            state['items']={k:r for k,r in state['items'].items() if r.get('applied')}; save_feedback(project,state); st.rerun()
        st.caption('Applied references are retained. Undo cancels pending decisions or a Skip review. To change an already saved reference, manage the reference file and review journal locally. All original candidates remain unchanged.')
        st.subheader('Import local images')
        dest=st.selectbox('Import into',['candidate','like','dislike','bad_crop'],format_func=lambda a:{'candidate':'Candidate images','like':'Positive references','dislike':'Negative references','bad_crop':'Technical negatives'}[a])
        uploads=st.file_uploader('Select images you have permission to process',type=['jpg','jpeg','png','webp'],accept_multiple_files=True)
        if st.button('Import images',disabled=not uploads):
            count=0; errors=0
            for u in uploads:
                try: count+=int(import_image(project,dest,u.getvalue()))
                except (OSError,ValueError): errors+=1
            st.session_state['notice']=f'Imported {count} images; {errors} rejected; duplicates skipped.'; st.rerun()
        st.caption('Files are saved locally, with content-based names. Candidate uploads are cropped when needed. Upload only authorized data. Reference overlaps are excluded from future independent target metrics.')
    with processing:
        st.subheader('Run GPU analysis')
        st.write('P3 — CLIP Contrastive · P6 — Multi-Interest · P8 — Elements')
        weight=st.slider('Negative profile weight',0.0,1.5,0.75,0.05)
        clusters=st.slider('Visual clusters',1,5,5)
        st.caption('Runs the three verified engines using the current local reference files. Existing original crops are reused; new sources are cropped with YOLO. No cloud inference.')
        if pending: st.warning('Apply or clear pending feedback first.')
        if st.button('Run GPU analysis',type='primary',disabled=bool(pending)):
            try:
                with st.spinner('Processing locally on GPU. Keep this browser tab open.'):
                    result=run_notebook(project,weight,clusters)
                st.session_state['notice']='Completed new run: '+result
            except (OSError,RuntimeError,ValueError): st.session_state['failure']='GPU analysis failed. Open data/27_user_feedback/last_gpu_run.log locally for details.'
            st.rerun()
    with evaluation:
        if run is not None:
            st.subheader('Historical target retrieval')
            metrics=report.get('historical_target_metrics',[])
            st.dataframe([{'Engine':r.get('pipeline'),'Known targets':r.get('annotated_target_total'),
                'Precision@10':r.get('precision@10'),'Recall@20':r.get('recall@20'),'AP':r.get('AP'),'NDCG@20':r.get('NDCG@20'),'Known wrong in Top-20':r.get('known_negative_top20')} for r in metrics],hide_index=True)
            st.caption('Saved metrics belong to the displayed completed run, not newly edited profiles. Small verified target set; not overall accuracy. New runs exclude recorded training source groups and exact reference matches from evaluation. Older v4.2 runs use the original evaluation protocol. Near duplicates may remain.')
            st.caption(f"Training source groups excluded: {len(report.get('training_groups',[]))}")
            if not metrics: st.info('No independent labelled targets remain in this run, or no target report is available.')
            st.subheader('Stage-specific timing')
            st.dataframe([{k:r.get(k) for k in ['pipeline_name','timing_scope','n_images','total_sec','vram_peak_gb']} for r in bench],hide_index=True)
            st.caption('Stage timings differ; shared GPU feature extraction and CPU scoring are not comparable as full run times.')
        else: st.info('No metrics yet.')
    with visual:
        if run is not None and profile: st.dataframe(english_profile(profile),hide_index=True)
        st.caption('Experimental text matches are not verified attributes or causal explanations.')

if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--run-engine': engine_entry(sys.argv[2])
    else: main()
