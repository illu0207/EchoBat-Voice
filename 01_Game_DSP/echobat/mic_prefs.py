"""Save deliberate gate changes separately from legacy window shutdown."""
import json
from uuid import uuid4
VALUES=(2.,2.7,3.5,4.5,6.,8.)

def load(path):
    try:
        value=json.loads(path.read_text(encoding='utf-8-sig'))
        return value if isinstance(value,dict) else {}
    except (OSError, ValueError):
        return {}

def store(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.'+uuid4().hex+'.tmp')
    tmp.write_text(json.dumps(data),encoding='utf-8')
    tmp.replace(path)

def read_gate(folder):
    saved=load(folder/'mic_gate.json').get('gate')
    if saved in VALUES:return saved
    old=load(folder/'settings.json').get('sensitivity')
    return old if old in VALUES and old!=3.5 else 6.

def change_gate(folder,value):
    if value not in VALUES:raise ValueError('Unknown gate')
    store(folder/'mic_gate.json',dict(gate=value))
    p=folder/'settings.json'
    store(p,dict(load(p),sensitivity=value))

