import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm


def read_file(filename):
    r = []
    with open(filename, 'r', encoding='utf-8') as f:
        for t in f:
            t = t.rstrip('\n\r')
            p = t.split('\t')
            while len(p) < 9:
                p.append('')
            p = p[:9]
            r.append(p)
    return r


def load_model():
    m = SentenceTransformer('BAAI/bge-m3')
    return m


def split(text):
    if pd.isna(text) or text == '':
        return []
    items = [s.strip() for s in str(text).split('|')]
    items = [s for s in items if s]
    return items


def create_text(t,a):
    r = []
    tl = split(t)
    if tl:
        if len(tl) == 1:
            r.append(f"song title :  {tl[0]}, and")
        else:
            r.append(f"song title :  {' or '.join(tl)}, and")
    al = split(a)
    if al:
        r.append(f"artist : {', '.join(al)}")
    if r:
        x = ', '.join(r)
        if x.endswith("and"):
            x+= " artist : null"
        return x
    else:
        return ""


def get_q_r(data):
    d = data
    qt = d[1] if len(d) > 1 else ''
    qa = d[2] if len(d) > 2 else ''

    rt = d[5] if len(d) > 5 else ''
    ra = d[6] if len(d) > 6 else ''

    q = create_text(qt, qa)
    r = create_text(rt, ra)
    return q, r


def sim(qry, ref, model):
    q = model.encode([qry], convert_to_tensor=False, normalize_embeddings=True, show_progress_bar=False)
    r = model.encode([ref], convert_to_tensor=False, normalize_embeddings=True, show_progress_bar=False)
    s = cosine_similarity(q, r)
    return float(s[0][0])


def run(f):
    d = read_file(f)
    m = load_model()
    g = []
    for i in tqdm(range(len(d)), desc='tt'):
        k = d[i]
        q, r = get_q_r(k)
        s = sim(q, r, m)
        t = k + [round(s, 2)]
        g.append(t)
    op = 'r.tsv'
    with open(op, 'w', encoding='utf-8') as f:
        for k in g:
            f.write('\t'.join([str(x) for x in k]) + '\n')


def main():
    f = 'a.tsv'
    try:
        run(f)
    except Exception as e:
        print(f"e : {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
