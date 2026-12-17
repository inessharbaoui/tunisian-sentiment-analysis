import re
import pandas as pd

def kind(t):
    a = bool(re.search('[\u0600-\u06FF]', t))
    b = bool(re.search('[A-Za-z]', t))
    return 'mixed' if a and b else 'arabic' if a else 'latin' if b else 'other'

def length(t):
    n = len(t.split())
    return '1-2 words' if n <= 2 else '3-6 words' if n <= 6 else '7+ words'

for name in ['tsac_test', 'tunizi']:
    e = pd.read_csv(f'data/errors_{name}.csv', keep_default_na=False, dtype={'text': str})
    e['script'] = e['text'].map(kind)
    e['length'] = e['text'].map(length)
    e['error'] = e.apply(lambda r: 'pos->neg' if r['label'] == 1 else 'neg->pos', axis=1)
    print('=====', name, 'errors:', len(e))
    print(e['error'].value_counts().to_string())
    print(e['script'].value_counts().to_string())
    print(e['length'].value_counts().to_string())
    e.sample(25, random_state=42).to_csv(f'results/error_sample_{name}.csv', index=False, encoding='utf-8-sig')
    print(e.sample(25, random_state=42)[['text', 'label', 'pred']].to_string())
