from __future__ import annotations

import hashlib
import html
import json
import os
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier

PROJECT_DIR = Path(__file__).resolve().parent
LOOKUP_PATH = PROJECT_DIR / 'lookups'
MODEL_DIR = PROJECT_DIR / 'models'
MODEL_PATH = MODEL_DIR / 'adoption_speed.cbm'
MODEL_META_PATH = MODEL_DIR / 'model_metadata.json'
EVENTS_PATH = PROJECT_DIR / 'runtime_data' / 'demo_events.jsonl'
MODEL = None
MODEL_META = None
MODEL_LOCK = threading.Lock()
DONATION_LOCK = threading.Lock()
SESSIONS: dict[str, list[float]] = {}

# Class 4 is right-censored; it has no known adoption-time midpoint.
BANDS = ['Adopted the same day', 'Adopted in 1–7 days', 'Adopted in 8–30 days',
         'Adopted in 31–90 days', 'Not adopted after 100 days']
NUMERIC_RANGES = {
    'age': (0, 240), 'size': (0, 4), 'fur': (0, 3),
    'vaccinated': (1, 3), 'dewormed': (1, 3), 'sterilized': (1, 3),
    'health': (0, 3), 'quantity': (1, 20), 'fee': (0, 10000),
    'videos': (0, 10), 'photos': (0, 30), 'daily': (1, 250), 'horizon': (1, 180),
}


def get_categories() -> dict[str, list[str]]:
    breeds = pd.read_csv(LOOKUP_PATH / 'PetFinder-BreedLabels.csv')
    colors = pd.read_csv(LOOKUP_PATH / 'PetFinder-ColorLabels.csv')
    states = pd.read_csv(LOOKUP_PATH / 'PetFinder-StateLabels.csv')
    return {
        'type': ['Cat', 'Dog'], 'gender': ['Male', 'Female', 'Mixed'],
        'breed': ['Unknown'] + sorted(set(breeds.BreedName.astype(str))),
        'color': ['Unknown'] + colors.ColorName.astype(str).tolist(),
        'state': ['Unknown'] + sorted(states.StateName.astype(str).tolist()),
    }


def option_html(values: list[str], selected: str) -> str:
    return ''.join('<option value="' + html.escape(value, quote=True) + '"'
                   + (' selected' if value == selected else '') + '>'
                   + html.escape(value) + '</option>' for value in values)


HTML = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sponsor a Stay | Pet care, made visible</title>
<style>
:root{--ink:#19342e;--muted:#65766f;--paper:#f5f4ec;--card:#fffefa;--green:#28664f;--lime:#d9f28d;--line:#e6e7dc;--shadow:0 22px 70px #163a2815}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}header{padding:24px max(22px,calc((100vw - 1180px)/2));display:flex;align-items:center;justify-content:space-between}.brand{font-weight:850;letter-spacing:-.04em;font-size:20px}.brand span{color:var(--green)}.badge{font-size:12px;font-weight:700;border:1px solid #cdd8c2;border-radius:99px;padding:8px 12px;color:var(--green);background:#ffffff8c}.wrap{max-width:1180px;margin:auto;padding:20px 22px 80px}.hero{display:grid;grid-template-columns:1.08fr .92fr;gap:40px;align-items:center;margin:26px 0 36px}.eyebrow{text-transform:uppercase;letter-spacing:.13em;font-size:11px;font-weight:800;color:var(--green)}h1{font-size:clamp(42px,6vw,72px);letter-spacing:-.065em;line-height:.99;margin:18px 0 20px;max-width:680px}.hero p{font-size:18px;color:var(--muted);max-width:580px}.visual{min-height:330px;border-radius:36px;background:linear-gradient(145deg,#c9e4be,#eff0c9 56%,#f6c78b);position:relative;overflow:hidden;display:grid;place-items:center;box-shadow:var(--shadow)}.sun{position:absolute;width:200px;height:200px;border-radius:50%;background:#ffefa1;top:24px;right:35px}.pet{position:relative;font-size:150px;filter:drop-shadow(0 16px 8px #29493226);z-index:1}.sticky-note{position:absolute;bottom:22px;left:24px;background:#fffef0;padding:12px 17px;border-radius:16px;transform:rotate(-4deg);font-weight:750}.grid{display:grid;grid-template-columns:1fr .78fr;gap:22px;align-items:start}.card{background:var(--card);border:1px solid var(--line);border-radius:26px;padding:26px;box-shadow:var(--shadow)}h2{letter-spacing:-.035em;font-size:24px;margin:0 0 7px}.sub{margin:0 0 20px;color:var(--muted);font-size:14px}.formgrid{display:grid;grid-template-columns:1fr 1fr;gap:14px}.field{display:flex;flex-direction:column;gap:6px}.wide{grid-column:1/-1}label{font-size:12px;font-weight:750;color:#456258}input,select{width:100%;min-width:0;border:1px solid #dfe4d8;background:white;border-radius:12px;padding:11px 12px;color:var(--ink);font:inherit;outline-color:#80ad79}button{border:0;background:var(--green);color:white;padding:13px 18px;border-radius:13px;font:inherit;font-weight:800;cursor:pointer}button:hover{background:#194e3a}.primary{width:100%;margin-top:17px}.secondary{background:#edf5d8;color:var(--ink)}.result{position:sticky;top:20px}.score{font-weight:850;font-size:40px;letter-spacing:-.05em}.pill{border-radius:15px;padding:9px 12px;background:#f5e5ce;color:#895522;font-size:13px;font-weight:750;margin-top:12px}.meter{height:10px;border-radius:99px;background:#eceee4;overflow:hidden;margin:16px 0 7px}.meter i{height:100%;display:block;width:0;background:linear-gradient(90deg,#87b96f,#e9ad64);border-radius:99px}.fine{font-size:12px;color:var(--muted)}.callout{background:#f5f7eb;border-radius:18px;padding:17px;margin:20px 0}.callout b{font-size:28px;letter-spacing:-.04em}.donate{display:grid;grid-template-columns:1fr auto;gap:10px;align-items:end;margin-top:18px}.status{font-size:13px;color:var(--green);font-weight:700;min-height:20px;margin-top:10px}.footer{margin-top:22px;font-size:12px;color:var(--muted);line-height:1.55}.how{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:22px 0 38px}.step{padding:18px;border-radius:20px;background:#e9eddd}.step b{display:block;margin-bottom:6px}.banner{display:flex;justify-content:space-between;gap:16px;align-items:center;padding:24px 27px;background:var(--ink);color:white;border-radius:24px}.banner p{margin:4px 0 0;color:#cfdbd2;font-size:14px}.banner strong{color:var(--lime);font-size:28px;white-space:nowrap}details{margin:17px 0}summary{font-weight:750;font-size:14px;cursor:pointer}.distribution{font-size:12px;display:grid;grid-template-columns:1fr auto;gap:5px 12px;margin-top:12px}.distribution span{color:var(--muted)}.section-label{margin:6px 0 -2px;padding-top:10px;border-top:1px solid var(--line);font-size:12px;font-weight:800;color:var(--green)}
@media(max-width:850px){.hero,.grid{grid-template-columns:1fr}.hero{gap:20px}.visual{min-height:230px}.pet{font-size:120px}.result{position:static}}@media(max-width:520px){header{padding:18px;gap:12px}.badge{font-size:10px}.wrap{padding:12px 14px 55px}.formgrid{grid-template-columns:1fr}.wide{grid-column:auto}.card{padding:19px}.how{grid-template-columns:1fr}.banner{align-items:flex-start;flex-direction:column}}
</style></head><body>
<header><div class="brand">🐾 <span>Sponsor</span> a Stay</div><div class="badge">Model-guided care plan · sandbox pledge</div></header>
<main class="wrap"><section class="hero"><div><div class="eyebrow">Care shouldn't wait for adoption</div><h1>Give every pet a little more time.</h1><p>Build a transparent care campaign from a rescue profile. A small local model highlights patterns of longer stays; you choose the care budget and planning period.</p></div><div class="visual" aria-label="Illustration of a rescue cat"><div class="sun"></div><div class="pet">🐱</div><div class="sticky-note">A little care goes a long way ♡</div></div></section>
<section class="banner"><div><b>Small gifts. Visible care.</b><p>Sandbox pledges are simulated. Visit PetFinder.my’s Medical Fund to choose a listed case or contribute to the shared fund.</p></div><div><div class="fine">Simulated only</div><strong id="raised">RM 0</strong></div></section>
<div class="grid" style="margin-top:22px"><section class="card"><h2>Build a care card</h2><p class="sub">Review each field before scoring. Every model input is shown below.</p><form id="profile"><div class="formgrid">
<div class="field"><label for="petname">Pet name</label><input id="petname" value="Milo" maxlength="40" required></div>
<div class="field"><label for="type">Species</label><select id="type">__TYPE__</select></div>
<div class="field"><label for="age">Age (months)</label><input id="age" type="number" min="0" max="240" step="1" value="4" required></div>
<div class="field"><label for="gender">Gender</label><select id="gender">__GENDER__</select></div>
<div class="field"><label for="breed">Primary breed</label><select id="breed">__BREED__</select></div>
<div class="field"><label for="breed2">Secondary breed / none listed</label><select id="breed2">__BREED2__</select></div>
<div class="field"><label for="state">State</label><select id="state">__STATE__</select></div>
<div class="field"><label for="quantity">Pets in this listing</label><input id="quantity" type="number" min="1" max="20" step="1" value="1" required></div>
<div class="field"><label for="size">Adult size</label><select id="size"><option value="0">Unknown</option><option value="1">Small</option><option value="2" selected>Medium</option><option value="3">Large</option><option value="4">Extra large</option></select></div>
<div class="field"><label for="fur">Fur length</label><select id="fur"><option value="0">Unknown</option><option value="1" selected>Short</option><option value="2">Medium</option><option value="3">Long</option></select></div>
<div class="field"><label for="color1">Primary color</label><select id="color1">__COLOR1__</select></div>
<div class="field"><label for="color2">Second color / none listed</label><select id="color2">__COLOR2__</select></div>
<div class="field"><label for="color3">Third color / none listed</label><select id="color3">__COLOR3__</select></div>
<div class="field"><label for="health">Health</label><select id="health"><option value="0">Unknown</option><option value="1" selected>Healthy</option><option value="2">Minor concern</option><option value="3">Serious concern</option></select></div>
<div class="field"><label for="vaccinated">Vaccination</label><select id="vaccinated"><option value="1">Vaccinated</option><option value="2">Not vaccinated</option><option value="3" selected>Unknown</option></select></div>
<div class="field"><label for="dewormed">Deworming</label><select id="dewormed"><option value="1">Dewormed</option><option value="2">Not dewormed</option><option value="3" selected>Unknown</option></select></div>
<div class="field"><label for="sterilized">Sterilization</label><select id="sterilized"><option value="1">Sterilized</option><option value="2">Not sterilized</option><option value="3" selected>Unknown</option></select></div>
<div class="field"><label for="fee">Adoption fee (RM)</label><input id="fee" type="number" min="0" max="10000" step="1" value="0" required></div>
<div class="field"><label for="photos">Number of profile photos</label><input id="photos" type="number" min="0" max="30" step="1" value="3" required></div>
<div class="field"><label for="videos">Number of profile videos</label><input id="videos" type="number" min="0" max="10" step="1" value="0" required></div>
<div class="section-label wide">Your care-budget assumptions</div>
<div class="field"><label for="daily">Daily care budget (RM)</label><input id="daily" type="number" min="1" max="250" step="1" value="8" required></div>
<div class="field"><label for="horizon">Planning period (days)</label><input id="horizon" type="number" min="1" max="180" step="1" value="30" required></div>
</div><button class="primary" type="submit">Create care card →</button><div class="status" id="scoreStatus" aria-live="polite">Review the profile and your budget assumptions.</div></form></section>
<aside class="card result"><div class="eyebrow">Longer-stay model score</div><div class="score" id="window">—</div><div class="fine">Score for historical classes 3–4: adopted in 31–90 days, or still not adopted after 100 days.</div><div class="meter"><i id="progress"></i></div><div class="fine" id="confidence">Model scores are not calibrated risk probabilities.</div><div class="pill" id="band">Most likely historical class appears here</div><details><summary>See all five model scores</summary><div class="distribution" id="distribution"></div></details><div class="callout"><div class="eyebrow">Your care-budget goal</div><b id="goal">RM 0</b><div class="fine" id="goalDetail">Your planning days × your daily budget</div></div><p class="sub" id="explanation">The model does not set this goal or predict a specific adoption date.</p><form class="donate" id="donate"><div class="field"><label for="amount">Try a sandbox pledge</label><select id="amount"><option value="5">RM 5</option><option value="10">RM 10</option><option value="25">RM 25</option><option value="50">RM 50</option></select></div><button type="submit" class="secondary">Record demo pledge</button></form><div class="status" id="donateStatus" aria-live="polite"></div><a href="https://www.petfinder.my/medicalfund.htm" target="_blank" rel="noopener noreferrer" style="display:block;text-align:center;margin-top:16px;padding:13px 18px;background:#d9f28d;color:#19342e;border-radius:13px;font-weight:850;text-decoration:none">Browse cases or donate to the Medical Fund ↗</a><div class="footer">PetFinder.my’s Medical Fund lets you browse listed cases and donate to a case, or contribute to a shared fund allocated to listed pets awaiting urgent funding. A gift is processed by PetFinder.my and is not linked to the fictional or test profile selected here. This demo never collects payment details.</div></aside></div>
<section class="how"><div class="step"><b>01 · Review the profile</b><span class="fine">A grouped-validation model compares attributes with historical Malaysian listings.</span></div><div class="step"><b>02 · Set a care plan</b><span class="fine">Choose a daily budget and period. The funding goal uses these editable assumptions.</span></div><div class="step"><b>03 · Choose a support path</b><span class="fine">Try a simulated sandbox pledge, or visit the Medical Fund to choose a listed case or contribute to the shared fund.</span></div></section>
<div class="footer">Model scope: historical Malaysian adoption listings. Class 4 is censored: it records no adoption after 100 days, not an eventual adoption time. Scores are uncalibrated and do not measure donation propensity, an individual pet’s fate, or the effect of funding. The model should support human review. It must not be used to withhold care. Profiles are processed locally. Only sandbox pledge amounts are saved; real donations go directly through PetFinder.my’s Medical Fund and are not counted by this demo.</div></main>
<script>
let currentProfile=null;const $=id=>document.getElementById(id);function msg(id,text){$(id).textContent=text}
async function jsonPost(path,data){const r=await fetch(path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});const j=await r.json();if(!r.ok)throw new Error(j.error||'Request failed');return j}
$('profile').addEventListener('submit',async e=>{e.preventDefault();msg('scoreStatus','Scoring this fresh profile…');const body={name:$('petname').value};for(const key of ['type','gender','breed','breed2','state','color1','color2','color3'])body[key]=$(key).value;for(const key of ['age','size','fur','vaccinated','dewormed','sterilized','health','quantity','fee','videos','photos','daily','horizon'])body[key]=+$(key).value;try{const d=await jsonPost('/api/score',body);currentProfile=body;msg('window',d.window);msg('band',d.band);msg('confidence',d.confidence);$('progress').style.width=d.progress+'%';msg('goal','RM '+d.goal);msg('goalDetail',d.goal_detail);msg('explanation',d.explanation);$('distribution').replaceChildren();for(const item of d.class_scores){const label=document.createElement('span');label.textContent=item.label;const value=document.createElement('b');value.textContent=(item.score*100).toFixed(1)+'%';$('distribution').append(label,value)}msg('donateStatus','');msg('scoreStatus','Care card ready for '+body.name+'.')}catch(err){currentProfile=null;msg('scoreStatus',err.message)}});
$('profile').addEventListener('input',()=>{currentProfile=null;msg('donateStatus','Create the updated care card before pledging.')});
$('donate').addEventListener('submit',async e=>{e.preventDefault();if(!currentProfile){msg('donateStatus','Create a care card before pledging.');return}msg('donateStatus','Recording a simulated pledge…');try{const d=await jsonPost('/api/pledge',{pet_name:currentProfile.name,amount:+$('amount').value});msg('raised','RM '+d.total);msg('donateStatus','Simulated pledge recorded locally. Thank you!')}catch(err){msg('donateStatus',err.message)}});
fetch('/api/health').then(r=>r.json()).then(d=>msg('raised','RM '+d.simulated_total_myr)).catch(()=>{});
</script></body></html>'''


def render_html() -> str:
    categories = get_categories()
    replacements = {
        'TYPE': ('type', 'Cat'), 'GENDER': ('gender', 'Male'),
        'BREED': ('breed', 'Domestic Short Hair'), 'BREED2': ('breed', 'Unknown'),
        'STATE': ('state', 'Selangor'), 'COLOR1': ('color', 'Black'),
        'COLOR2': ('color', 'White'), 'COLOR3': ('color', 'Unknown'),
    }
    content = HTML
    for placeholder, (category, selected) in replacements.items():
        content = content.replace('__' + placeholder + '__', option_html(categories[category], selected))
    return content


def load_model():
    global MODEL, MODEL_META
    if MODEL is None:
        with MODEL_LOCK:
            if MODEL is None:
                if not MODEL_PATH.exists() or not MODEL_META_PATH.exists():
                    raise FileNotFoundError('Model is not trained yet. Run train_model.py first.')
                model = CatBoostClassifier()
                model.load_model(str(MODEL_PATH))
                meta = json.loads(MODEL_META_PATH.read_text(encoding='utf-8'))
                MODEL, MODEL_META = model, meta
    return MODEL, MODEL_META


def validate_profile(payload: dict) -> dict:
    clean = {}
    name = payload.get('name')
    if not isinstance(name, str) or not name.strip() or len(name) > 40:
        raise ValueError('name must contain 1–40 characters')
    clean['name'] = name.strip()
    categories = get_categories()
    for key, category in [('type', 'type'), ('gender', 'gender'), ('breed', 'breed'),
                          ('breed2', 'breed'), ('state', 'state'), ('color1', 'color'),
                          ('color2', 'color'), ('color3', 'color')]:
        if not isinstance(payload.get(key), str) or payload[key] not in categories[category]:
            raise ValueError(f'{key} must be one of the listed options')
        clean[key] = payload[key]
    for key, (low, high) in NUMERIC_RANGES.items():
        value = payload.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value) or int(value) != value:
            raise ValueError(f'{key} must be an integer')
        if not low <= value <= high:
            raise ValueError(f'{key} must be between {low} and {high}')
        clean[key] = int(value)
    return clean


def to_model_row(payload: dict) -> pd.DataFrame:
    row = {
        'Type': payload['type'], 'Breed1': payload['breed'], 'Breed2': payload['breed2'],
        'Gender': payload['gender'], 'Color1': payload['color1'], 'Color2': payload['color2'],
        'Color3': payload['color3'], 'State': payload['state'], 'Age': payload['age'],
        'MaturitySize': payload['size'], 'FurLength': payload['fur'],
        'Vaccinated': payload['vaccinated'], 'Dewormed': payload['dewormed'],
        'Sterilized': payload['sterilized'], 'Health': payload['health'],
        'Quantity': payload['quantity'], 'Fee': payload['fee'],
        'VideoAmt': payload['videos'], 'PhotoAmt': payload['photos'],
    }
    _, meta = load_model()
    return pd.DataFrame([{key: row[key] for key in meta['features']}])


def score_profile(payload: dict) -> dict:
    profile = validate_profile(payload)
    model, _ = load_model()
    probs = np.asarray(model.predict_proba(to_model_row(profile))[0], dtype=float)
    if probs.shape != (5,) or not np.isfinite(probs).all():
        raise RuntimeError('Model returned an invalid score vector')
    longer_stay_score = float(probs[3] + probs[4])
    modal = int(np.argmax(probs))
    goal = profile['horizon'] * profile['daily']
    return {
        'window': f'{longer_stay_score:.0%}',
        'band': 'Most likely historical class: ' + BANDS[modal],
        'confidence': 'Uncalibrated model score; it is not an individual risk estimate.',
        'progress': round(100 * longer_stay_score), 'goal': goal,
        'goal_detail': f"{profile['horizon']} chosen planning days × RM {profile['daily']}/day",
        'explanation': f"{profile['name']}'s care goal uses your chosen budget and period. The model highlights longer-stay patterns; it does not estimate a specific adoption date or set this funding goal.",
        'longer_stay_score': longer_stay_score,
        'class_scores': [{'label': band, 'score': float(score)} for band, score in zip(BANDS, probs)],
        'class_probabilities': [round(float(x), 4) for x in probs],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = 'SponsorAStay/0.3'

    def log_message(self, format, *args):
        return

    def _send(self, status: int, body: bytes, content_type: str = 'application/json; charset=utf-8', cookie: str | None = None):
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Content-Length', str(len(body)))
        if cookie:
            self.send_header('Set-Cookie', cookie)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, value: dict, cookie: str | None = None):
        self._send(status, json.dumps(value, ensure_ascii=False).encode('utf-8'), cookie=cookie)

    def do_GET(self):
        route = urlparse(self.path).path
        if route == '/':
            self._send(200, render_html().encode('utf-8'), 'text/html; charset=utf-8')
            return
        if route == '/api/health':
            model_ready = False
            try:
                load_model()
                model_ready = True
            except Exception:
                pass
            self._json(200 if model_ready else 503, {'ok': model_ready, 'model_ready': model_ready,
                             'mode': 'PetFinder.my Medical Fund link + sandbox pledge',
                             'simulated_total_myr': get_demo_total()})
            return
        self._json(404, {'error': 'Not found'})

    def do_POST(self):
        try:
            length = int(self.headers.get('Content-Length', '0'))
            if not 0 < length <= 100_000:
                return self._json(413, {'error': 'Expected a JSON body of at most 100 KB'})
            payload = json.loads(self.rfile.read(length).decode('utf-8'))
            if not isinstance(payload, dict):
                return self._json(400, {'error': 'Expected a JSON object'})
            route = urlparse(self.path).path
            if route == '/api/score':
                return self._json(200, score_profile(payload))
            if route == '/api/pledge':
                return self.pledge(payload)
            return self._json(404, {'error': 'Not found'})
        except FileNotFoundError as exc:
            return self._json(503, {'error': str(exc)})
        except (ValueError, TypeError, OverflowError, UnicodeDecodeError) as exc:
            return self._json(400, {'error': f'Invalid input: {exc}'})
        except Exception:
            return self._json(500, {'error': 'The request failed. Please try again.'})

    def pledge(self, payload: dict):
        amount = payload.get('amount')
        pet_name = payload.get('pet_name')
        if isinstance(amount, bool) or not isinstance(amount, int) or amount not in {5, 10, 25, 50}:
            return self._json(400, {'error': 'Choose one of the listed pledge amounts.'})
        if not isinstance(pet_name, str) or not pet_name.strip() or len(pet_name) > 40:
            return self._json(400, {'error': 'Create a valid care card first.'})
        cookies = self.headers.get('Cookie', '')
        sid = next((part.strip().split('=', 1)[1] for part in cookies.split(';')
                    if part.strip().startswith('sponsor_session=')), '')
        if not re.fullmatch(r'[0-9a-f]{32}', sid):
            sid = uuid.uuid4().hex
        cookie = f'sponsor_session={sid}; HttpOnly; SameSite=Strict; Path=/; Max-Age=3600'
        now = time.time()
        with DONATION_LOCK:
            for old_sid in list(SESSIONS):
                if not any(now - t < 3600 for t in SESSIONS[old_sid]):
                    del SESSIONS[old_sid]
            recent = [t for t in SESSIONS.get(sid, []) if now - t < 3600]
            if len(recent) >= 3:
                return self._json(429, {'error': 'Demo limit: up to 3 simulated pledges per hour per browser.'}, cookie)
            recent.append(now)
            SESSIONS[sid] = recent
            EVENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            event = {'timestamp_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(now)),
                     'amount_myr_simulated': amount,
                     'session_hash': hashlib.sha256(sid.encode()).hexdigest()[:16]}
            with EVENTS_PATH.open('a', encoding='utf-8') as handle:
                handle.write(json.dumps(event, ensure_ascii=False) + '\n')
            total = get_demo_total()
        return self._json(200, {'total': total}, cookie)


def get_demo_total() -> int:
    total = 0
    if EVENTS_PATH.exists():
        for line in EVENTS_PATH.read_text(encoding='utf-8').splitlines():
            try:
                total += int(json.loads(line).get('amount_myr_simulated', 0))
            except (ValueError, TypeError, json.JSONDecodeError):
                continue
    return total


if __name__ == '__main__':
    host = os.environ.get('HOST', '127.0.0.1')
    port = int(os.environ.get('PORT', '8765'))
    print(f'Sponsor a Stay demo: http://{host}:{port}')
    print('Sandbox pledges are simulated; real gifts can be made through PetFinder.my Medical Fund.')
    ThreadingHTTPServer((host, port), Handler).serve_forever()
