import re
from decimal import Decimal
from fractions import Fraction

def normalize(value):
    if value is None:
        return None
    s = str(value).strip().translate(str.maketrans({'−':'-', ',':'.', '\u00a0':' ', '\u202f':' ', '*':None, '`':None})).strip()
    s = re.sub(r'(?<=\d)\s+(?=\d{3}(?:\D|$))', '', s)
    if re.fullmatch(r'[+-]?\d+\s*/\s*\d+', s):
        a,b = map(int,s.split('/'))
        return str(Fraction(a,b)) if b else None
    if not re.fullmatch(r'[+-]?\d+(?:\.\d+)?',s):
        return None
    d = Decimal(s)
    if not d: return '0'
    s = format(d,'f')
    return s.rstrip('0').rstrip('.') if '.' in s else s

def extract(output):
    matches = re.findall(r'^\s*\**\s*Відповідь\s*:\s*(.*?)\s*$',output,re.I|re.M)
    s = matches[-1] if matches else output.strip()
    return normalize(re.sub(r'^\s*число\s+','',s,flags=re.I).strip().rstrip('.!'))


MODELS = {'mamay': 'INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0', 'gemma': 'google/gemma-3-4b-it'}

def load(name):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    tok = AutoTokenizer.from_pretrained(MODELS[name], padding_side='left')
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.float32)
    model = AutoModelForImageTextToText.from_pretrained(MODELS[name], quantization_config=q, torch_dtype=torch.float32, device_map='balanced').eval()
    return (model, tok)


def prompts(train, val):
    examples = train.drop(index=val.index).sample(n=3, random_state=42)
    shots = '\n\n'.join((f'Задача: {r.statement}\nВідповідь: {r.answer}' for r in examples.itertuples()))
    common = ' Використовуй крапку для десяткових чисел. Звичайні дроби записуй як скорочений дріб a/b.'
    return {'baseline': 'Розв’яжи задачу з математики українською. Коротко покажи обчислення. В останньому рядку напиши «Відповідь: <число>» без одиниць виміру. Якщо задача просить звичайний дріб, запиши його у форматі a/b і скороти. Для десяткового дробу використовуй крапку.', 'direct': "Розв'яжи задачу. Дай тільки число в форматі «Відповідь: число». Без одиниць виміру." + common, 'reasoning': "Розв'яжи задачу українською. Коротко покажи обчислення. В останньому рядку напиши «Відповідь: число» без одиниць виміру." + common, 'few_shot': "Розв'яжи задачу за прикладами. В останньому рядку напиши «Відповідь: число» без одиниць виміру.\n\nПриклади:\n" + shots + common}

import hashlib
import json

def generate(model, tok, frame, prompt, cache, batch):
    import torch
    ids = frame.id.tolist()
    key = hashlib.sha256(json.dumps([model.name_or_path, prompt, 192, ids, frame.statement.tolist()], ensure_ascii=False).encode()).hexdigest()
    records = []
    if cache.exists():
        state = json.loads(cache.read_text())
        if state['key'] != key:
            raise ValueError('Cache mismatch: ' + str(cache))
        records = state['records']
        if [r['id'] for r in records] != ids[:len(records)]:
            raise ValueError('Cache order mismatch')
    for start in range(len(records), len(frame), batch):
        rows = frame.iloc[start:start + batch]
        texts = [tok.apply_chat_template([{'role': 'user', 'content': prompt + '\n\nЗадача:\n' + s}], tokenize=False, add_generation_prompt=True) for s in rows.statement]
        inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors='pt').to(model.get_input_embeddings().weight.device)
        with torch.inference_mode():
            y = model.generate(**inputs, max_new_tokens=192, do_sample=False, pad_token_id=tok.pad_token_id)
        outputs = tok.batch_decode(y[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        if len(outputs) != len(rows):
            raise RuntimeError('Generation count mismatch')
        records.extend((dict(id=i, prediction=extract(t), output=t) for i, t in zip(rows.id, outputs)))
        tmp = cache.with_suffix('.tmp')
        tmp.write_text(json.dumps({'key': key, 'records': records}, ensure_ascii=False))
        tmp.replace(cache)
        print(cache.name, len(records), len(frame), flush=True)
    return records

import gc
import pandas as pd

def validate_final(a, train, val, ps):
    examples = train.drop(index=val.index).sample(n=3, random_state=42)
    available = train.drop(index=val.index.union(examples.index))
    earlier = available.sample(n=100, random_state=2026)
    evaluation = available.drop(index=earlier.index).sample(n=100, random_state=772)
    model, tok = load('mamay')
    rec = generate(model, tok, evaluation, ps['baseline'], a.out / 'val_baseline.json', a.batch_size)
    answers = {r['id']: r['prediction'] or '0' for r in rec}
    zeros = evaluation[evaluation.id.map(answers).eq('0')]
    retries = generate(model, tok, zeros, ps['few_shot'], a.out / 'val_retry.json', a.batch_size)
    answers.update({r['id']: r['prediction'] for r in retries if r['prediction'] is not None})
    result = evaluation[['id', 'answer']].copy()
    result['prediction'] = result.id.map(answers)
    result['correct'] = result.answer.map(normalize).eq(result.prediction)
    result.to_csv(a.out / 'validation_final.csv', index=False)
    print('Accuracy:', result.correct.mean())
    return

def compare_prompts(a, val, ps):
    for name in a.models:
        model, tok = load(name)
        for strategy in ['direct', 'reasoning', 'few_shot']:
            tag = f'{name}_{strategy}'
            rec = generate(model, tok, val, ps[strategy], a.out / f'{tag}.json', a.batch_size)
            rows = val[['id', 'skill', 'answer']].merge(pd.DataFrame(rec), on='id', validate='one_to_one')
            rows['expected'] = rows.answer.map(normalize)
            rows['correct'] = rows.prediction.notna() & rows.prediction.eq(rows.expected)
            rows.to_csv(a.out / f'{tag}.csv', index=False)
            print(tag, rows.correct.mean(), rows.prediction.isna().sum())
            print(rows.groupby('skill').correct.agg(['count', 'mean']))
        del model, tok
        gc.collect()
        import torch
        torch.cuda.empty_cache()
    return

import pandas as pd

def read(path): return pd.read_csv(path,dtype=str,keep_default_na=False)

def make_submission(a, p, test, sample, ps):
    model, tok = load('mamay')
    if a.mode == 'baseline':
        rec = generate(model, tok, test, ps['baseline'], a.out / 'baseline_progress.json', a.batch_size)
        by_id = {r['id']: r['prediction'] or '0' for r in rec}
    else:
        if not a.baseline:
            p.error('--baseline required')
        base = read(a.baseline)
        if list(base.columns) != ['id', 'answer'] or not base.id.is_unique or set(base.id) != set(test.id):
            raise ValueError('Invalid baseline')
        by_id = dict(zip(base.id, base.answer))
        zeros = test[test.id.map(by_id).eq('0')]
        rec = generate(model, tok, zeros, ps['few_shot'], a.out / 'retry_progress.json', a.batch_size)
        by_id.update({r['id']: r['prediction'] for r in rec if r['prediction'] is not None})
    result = sample[['id']].copy()
    result['answer'] = result.id.map(by_id)
    if result.answer.isna().any() or not result.answer.str.fullmatch('-?\\d+(?:\\.\\d+|/\\d+)?').all():
        raise ValueError('Invalid output')
    result.to_csv(a.out / f'submission_{a.mode}.csv', index=False)

import argparse
from pathlib import Path

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', required=True, choices=['validation', 'baseline', 'retry', 'validate-final'])
    p.add_argument('--data', required=True, type=Path)
    p.add_argument('--out', type=Path, default=Path('outputs'))
    p.add_argument('--baseline', type=Path)
    p.add_argument('--batch-size', type=int, default=4)
    p.add_argument('--validation-size', type=int, default=60)
    p.add_argument('--models', nargs='+', choices=MODELS, default=['mamay'])
    a = p.parse_args()
    if a.batch_size < 1:
        p.error('Positive batch size required')
    train, test, sample = [read(a.data / f'{n}.csv') for n in ['train', 'test', 'sample_submission']]
    if not test.id.is_unique or not sample.id.is_unique or set(test.id) != set(sample.id):
        raise ValueError('ID mismatch')
    val = train.sample(n=a.validation_size, random_state=42)
    ps = prompts(train, val)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == 'validate-final':
        validate_final(a, train, val, ps)
    elif a.mode == 'validation':
        compare_prompts(a, val, ps)
    else:
        make_submission(a, p, test, sample, ps)

if __name__ == '__main__':
    main()
