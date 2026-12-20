import os
os.environ['ANONYMIZED_TELEMETRY'] = 'False'
from pathlib import Path
from time import perf_counter
import json
import chromadb
import numpy as np
from sentence_transformers import SentenceTransformer


OUT = Path('outputs')
QUESTIONS = [
    'How long can thawed vials stay refrigerated?',
    'What transport excursions require quarantine?',
    'Which age groups require pediatric doses?',
    'What allergic reactions are contraindications?',
    'When must severe adverse events be reported?',
    'Who won the football championship?'
]


def open_index():
    encoder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cpu')
    db = chromadb.PersistentClient(path=str(OUT / 'chroma_store'))
    collection = db.get_or_create_collection('guidelines', embedding_function=None,
                                             metadata={'hnsw:space': 'cosine'})
    return encoder, collection


def build_index(path='data/mrna_safety_guidelines.txt'):
    encoder, collection = open_index()
    text = Path(path).read_text(encoding='utf-8-sig')
    tokenizer = encoder.tokenizer
    tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                       verbose=False)['offset_mapping']
    # Balanced windows avoid a tiny tail. Preserve original characters for citations.
    count = int(np.ceil((len(tokens)-50)/450))
    boundaries = np.linspace(0, len(tokens)-50, count+1, dtype=int)
    chunks = [text[tokens[a][0]:tokens[b+49][1]] for a, b in zip(boundaries, boundaries[1:])]
    print('Tokens:', np.diff(boundaries)+50)
    if collection.count():
        collection.delete(ids=collection.get()['ids'])
    collection.add(ids=[str(i) for i in range(count)], documents=chunks,
                   embeddings=embed(encoder, chunks))
    return encoder, collection


def embed(encoder, texts):
    # Pool smaller spans so MiniLM's context limit never drops the end of a chunk.
    vectors = []
    for text in texts:
        ids = encoder.tokenizer.encode(text, add_special_tokens=False, verbose=False)
        spans = [encoder.tokenizer.decode(ids[i:i+200]) for i in range(0, len(ids), 200)]
        vectors.append(encoder.encode(spans, normalize_embeddings=True).mean(axis=0))
    return np.stack(vectors)


def query_guidelines(vectorstore, question, k=3):
    encoder, collection = vectorstore
    if not 1 <= k <= collection.count():
        raise ValueError('k outside collection size')
    start = perf_counter()
    result = collection.query(query_embeddings=embed(encoder, [question]), n_results=k)
    elapsed = perf_counter()-start
    docs = result['documents'][0]
    with (OUT/'queries.jsonl').open('a', encoding='utf8') as log:
        print(json.dumps(dict(question=question, seconds=elapsed, chunks=docs,
                              distances=result['distances'][0])), file=log)
    return docs, elapsed


if __name__ == '__main__':
    store = build_index()
    rows = ['Question | Top result | Seconds', '---|---|---:']
    for question in QUESTIONS:
        docs, elapsed = query_guidelines(store, question)
        rows.append(f'{question} | {docs[0].replace(chr(10), " ")} | {elapsed:.5f}')
        print(question, docs[0][:50])
    (OUT/'retrieval.md').write_text('\n'.join(rows), encoding='utf8')
