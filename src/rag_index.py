import os
os.environ['ANONYMIZED_TELEMETRY'] = 'False'
from pathlib import Path
from time import perf_counter
import json
import re
from langchain_text_splitters.base import Tokenizer, split_text_on_tokens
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
    OUT.mkdir(exist_ok=True)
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
    # LangChain windows over token positions preserve the source casing and punctuation.
    count = max(1, round((len(tokens)-50)/300))
    width = int(np.ceil((len(tokens)-50)/count)) + 50
    def original_span(ids):
        # Expand partial words at a cut; retain the exact characters for citations.
        start, end = tokens[ids[0]][0], tokens[ids[-1]][1]
        while start and text[start-1].isalnum() and text[start].isalnum():
            start -= 1
        while end < len(text) and text[end-1].isalnum() and text[end].isalnum():
            end += 1
        return text[start:end]
    splitter = Tokenizer(chunk_overlap=50, tokens_per_chunk=width,
                         encode=lambda _: list(range(len(tokens))),
                         decode=original_span)
    chunks = split_text_on_tokens(text=text, tokenizer=splitter)
    count = len(chunks)
    print('Tokens:', [len(tokenizer.encode(c, add_special_tokens=False, verbose=False)) for c in chunks])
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
    if not collection.count():
        raise RuntimeError('Build the index first: python src/rag_index.py')
    if not 1 <= k <= collection.count():
        raise ValueError('k outside collection size')
    start = perf_counter()
    docs, distances = [], []
    if question.strip():
        result = collection.query(query_embeddings=embed(encoder, [question.strip()]), n_results=k)
        distances = result['distances'][0]
        # Reject weak matches rather than treating the nearest text as evidence.
        if distances[0] <= .74:
            docs = result['documents'][0]
    elapsed = perf_counter()-start
    with (OUT/'retrieval_metrics.jsonl').open('a', encoding='utf8') as log:
        print(json.dumps(dict(seconds=elapsed, matches=len(docs),
                              distances=distances)), file=log)
    return docs, elapsed


def answer(store, question):
    """Extract a source sentence instead of fabricating an answer."""
    docs, _ = query_guidelines(store, question)
    if not docs:
        return 'No supporting passage.'
    sentences = list(dict.fromkeys(s.strip() for doc in docs
        for s in re.split(r'\n|(?<=\.) +', doc) if len(s) > 35 and s.endswith('.')))
    if not sentences:
        return 'No supporting passage.'
    vectors = store[0].encode([question, *sentences], normalize_embeddings=True)
    scores = vectors[1:] @ vectors[0]
    return sentences[scores.argmax()] if scores.max() >= .32 else 'No supporting passage.'


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        print(answer(open_index(), ' '.join(sys.argv[1:])))
        sys.exit()
    store = build_index()
    rows = ['Question | Top result | Seconds', '---|---|---:']
    for question in QUESTIONS:
        docs, elapsed = query_guidelines(store, question)
        if not docs:
            rows.append(f'{question} | No supporting passage | {elapsed:.5f}')
            continue
        rows.append(f'{question} | {docs[0].replace(chr(10), " ")} | {elapsed:.5f}')
        print(question, docs[0][:50])
    (OUT/'retrieval.md').write_text('\n'.join(rows), encoding='utf8')
