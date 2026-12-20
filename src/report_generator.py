import json
import re
from time import perf_counter
import joblib
import numpy as np
import pandas as pd
from langchain_core.runnables import RunnableLambda
from schemas import ClinicalSafetyReport, NOTICE
from risk_model import FEATURES, OUT
from rag_index import open_index, query_guidelines

SYSTEM_PROMPT = """Use only the model result and retrieved excerpts. Never recommend a dose
that contradicts an excerpt. Never invent metrics, statistics or guidelines.
If evidence is insufficient, set eligibility false and explain why in Reasoning_Steps.
Always include the disclaimer: """ + NOTICE


def local_generator():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    import torch
    name = 'google/flan-t5-base'
    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForSeq2SeqLM.from_pretrained(name).eval()

    @torch.inference_mode()
    def generate(request):
        # Closed-choice decoding: each letter expands to one complete JSON document.
        choices = request['choices']
        prompt = request['prompt'] + '\nChoose the most relevant warning for review. Answer with a letter.\n'
        prompt += '\n'.join(f'{key}: {value["FDA_Safety_Warnings_Cited"][0]}'
                            for key, value in choices.items())
        inputs = tokenizer(prompt, return_tensors='pt')
        allowed = [tokenizer.encode(key, add_special_tokens=False)[0] for key in choices]
        token = model.generate(**inputs, max_new_tokens=1,
                               prefix_allowed_tokens_fn=lambda batch, ids: allowed)[0, -1].item()
        return json.dumps(choices[list(choices)[allowed.index(token)]])
    return RunnableLambda(generate)


def generate_report(label, probability, chunks, llm):
    evidence = '\n'.join(chunks)
    warnings = [s for s in re.split(r'(?<=[.])\s+|\n', evidence)
                if s.endswith('.') and any(term in s.lower() for term in
                ('secondary clinician review', 'contraindications', 'must be documented',
                 'should be monitored', 'severe allergic reaction'))]
    risk = f'Model prediction: {label}; estimated class 1 probability: {probability:.3f}.'
    # The course source cannot establish individual clearance. Zero means no dose issued.
    base = dict(Eligible_For_Vaccine=False, Recommended_Dose_mg=0.0,
                Reasoning_Steps=[risk, 'The score and course excerpts cannot establish individual eligibility. No dose issued.'],
                FDA_Safety_Warnings_Cited=[], Disclaimer=NOTICE)
    if not warnings:
        return ClinicalSafetyReport(**base)
    choices = {chr(65+i): dict(base, FDA_Safety_Warnings_Cited=[w])
               for i, w in enumerate(dict.fromkeys(warnings)) if i < 4}
    for attempt in range(2):
        raw = llm.invoke(dict(prompt=SYSTEM_PROMPT+'\n'+risk, choices=choices))
        try:
            report = ClinicalSafetyReport.model_validate_json(raw)
            if report.Eligible_For_Vaccine or report.Recommended_Dose_mg > 0:
                return ClinicalSafetyReport(**dict(base, FDA_Safety_Warnings_Cited=[warnings[0]]))
            if report.model_dump() not in choices.values():
                raise ValueError('Unsupported report content')
            return report
        except ValueError as error:
            if attempt:
                raise ValueError('Invalid report after two attempts') from error


def save(report, name):
    folder = OUT/'reports'
    folder.mkdir(exist_ok=True)
    (folder/f'{name}.json').write_text(report.model_dump_json(indent=2), encoding='utf8')
    lines = [f'# Course case {name}', '**'+report.Disclaimer+'**',
             'Eligibility not established · No dose issued (0 mg).', '## Basis',
             *report.Reasoning_Steps, '## Course excerpts (not FDA guidance)',
             *['> '+s for s in report.FDA_Safety_Warnings_Cited]]
    (folder/f'{name}.md').write_text('\n\n'.join(lines), encoding='utf8')


if __name__ == '__main__':
    store = open_index()
    llm = local_generator()
    model = joblib.load(OUT/'risk_model.joblib')
    df = pd.read_csv('data/patient_records_clean.csv', keep_default_na=False).set_index('Patient_ID')
    times = []
    for pid in np.load(OUT/'roc.npz')['ids'][:5]:
        row = df.loc[[pid], FEATURES]
        p = model.predict_proba(row)[0, 1]
        query = f'Age {row.Age.iloc[0]}, dose {row.Vaccine_Dose_mcg.iloc[0]} micrograms: age bands, precautions and secondary review?'
        chunks, latency = query_guidelines(store, query)
        start = perf_counter()
        report = generate_report('higher' if p >= .5 else 'lower', p, chunks, llm)
        times.append([latency, perf_counter()-start])
        save(report, pid)
        print(pid, times[-1])
    np.save(OUT/'latency.npy', times)
