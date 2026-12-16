from functools import lru_cache
from pathlib import Path
from evaluation.common import canonical, digest_bytes, fingerprint, strict_json
from experiments.persistence import save
from tokenization import load_tokenizer, VOCABULARY_FILE

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'data/table_extraction'
OUT = ROOT/'results/phase2_aoe'
PREP = OUT/'vcl-sese-preparation-v1'
LIVE = OUT/'vcl-sese-live-v1'
OLD = OUT/'hard-sese-v2-live-v1'
HYBRID = OUT/'decisions-hybrid-live-v4'
PARENT = OUT/'decisions-hybrid-preparation-v4/plan.json'
ARMS = ('VCL-BASE','VCL-SESE')
N, REPS, MINIMUM = 10, 3, 5
OUTPUT, LIMIT = 8192, 500000
MODEL = 'gpt-6-luna'
GATE = dict(min_samples=5, valid_pool=54, valid_refinements=18, scored=24,
            minimum_projected_remaining_ratio=1.0, unresolved=0)

def load(p):
    return strict_json(p.read_bytes())

def freeze(p, data):
    save(p, data, immutable=True)

def sha(p):
    return digest_bytes(p.read_bytes())

@lru_cache(maxsize=1)
def tokenizer():
    return load_tokenizer(ROOT/'cache/tokenizers'/VOCABULARY_FILE)

def tokens(value):
    text = value if isinstance(value,str) else canonical(value).decode()
    return len(tokenizer().encode_ordinary(text))

def records(group, ids):
    file = DATA/('pilot.jsonl' if group=='development' else 'test.jsonl')
    rows = {r['record_id']:r for r in map(strict_json,file.read_bytes().splitlines())}
    return [rows[q] for q in ids]

def require(ok, message):
    if not ok:
        raise ValueError(message)
