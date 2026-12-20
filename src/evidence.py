"""Conservative, source-linked checks for the synthetic primary-series exercise."""
import re
from decimal import Decimal
from dataclasses import dataclass
import math
import pandas as pd
from data_pipeline import FEATURES

UNIT = r'(?:mg|milligrams?|mcg|[µμu]g|micrograms?)\b'
NUM = r'(?:\d+(?:\.\d+)?|\.\d+)'
CAP = r'(?:max(?:imum)?\b|upper (?:bound|limit)|ceiling|capped at|cap of|not (?:to )?exceed|no (?:more|higher|greater) than|at most|up to|must be below|less than|≤|<)'
RANGE = re.compile(fr'({NUM})\s*({UNIT})?\s*(?:to|and|[-–—])\s*({NUM})\s*({UNIT})', re.I)


def mcg(value, unit):
    return Decimal(value) * (1000 if unit.lower().startswith(('mg','milli')) else 1)


def sentences(chunks):
    return list(dict.fromkeys(s.strip() for c in chunks for s in
                re.split(r'[\r\n]+|(?<=[.!?])\s+', c) if s.strip()))


def relevant_age(sentence, age):
    interval = re.search(r'(?:ages?|aged)\s*(\d+)\s*(?:to|[-–])\s*(\d+)', sentence, re.I)
    if interval:
        return int(interval[1]) <= age <= int(interval[2])
    lower = re.search(r'(\d+)\s*(?:years?\s*)?(?:and older|or older|\+)', sentence, re.I)
    if lower:
        return age >= int(lower[1])
    upper = re.search(r'(?:under|younger than)\s*(\d+)', sentence, re.I)
    return age < int(upper[1]) if upper else True


@dataclass(frozen=True)
class Check:
    allowed: bool
    amount: float
    reason: str
    citations: tuple


def assess(label, chunks, profile):
    """Validate only this guide's exercise; unrecognized dose ceilings fail closed."""
    def defer(reason, *quotes):
        return Check(False, 0.0, reason, tuple(q for q in quotes if q))
    unknown = defer('Insufficient evidence or incomplete case; simulation deferred.')
    if not profile or any(pd.isna(profile.get(k)) for k in FEATURES):
        return unknown
    age, count = profile['Age'], profile['Pre_Existing_Conditions']
    prior = profile['Prior_Reaction_History']
    if not all(math.isfinite(float(profile[k])) for k in FEATURES if k != 'Prior_Reaction_History'):
        return unknown
    if age < 12 or age > 120 or count < 0 or prior not in ('None','Mild','Moderate'):
        return unknown
    dose = Decimal(str(profile['Vaccine_Dose_mcg']))
    lines = sentences(chunks)
    def find(pattern):
        return next((s for s in lines if re.search(pattern, s, re.I) and s.endswith('.')), '')
    age_rule = find(r'ages?\s*65 and older:' if age >= 65 else r'ages?\s*12 to 64 years:')
    history = find(r'prior history of a moderate reaction')
    conditions = find(r'three or more relevant pre-existing conditions')
    review = find(r'doses above .*secondary clinician review')
    bands = []
    for s in lines:
        if not relevant_age(s, age):
            continue
        if re.search(r'primary[- ]series', s, re.I):
            match = RANGE.search(s[re.search(r'primary[- ]series',s,re.I).end():])
            if match and s.endswith('.'):
                bands.append((mcg(match[1],match[2] or match[4]),mcg(match[3],match[4]),s))
        if not re.search(CAP, s, re.I) or not re.search(fr'\bdos(?:e|ing)|{NUM}\s*{UNIT}',s,re.I):
            continue
        amounts = re.findall(fr'({NUM})\s*({UNIT})',s,re.I)
        if len(amounts) != 1 or re.search(r'/\s*(?:kg|m[lL]|m2)|per (?:kilogram|kg|ml)|\d[,/]\d|\d[eE][+-]?\d', s, re.I):
            return defer('Unresolved limit in the source; simulation deferred.', s)
        bound = mcg(*amounts[0])
        strict = re.search(r'below|less than|<(?![=])',s,re.I)
        if dose > bound or (strict and dose == bound):
            return defer('Candidate exceeds a retrieved constraint; simulation deferred.',s)
    if not bands or not all([age_rule,history,conditions,review]):
        return unknown
    for low, high, source in bands:
        if not low <= dose <= high:
            return defer('Outside the retrieved exercise range; no amount issued.',source,review)
    if prior == 'Moderate':
        return defer('The recorded reaction history triggers exercise review.',history)
    if count >= 3 or (age >= 65 and count >= 2):
        return defer('The condition count triggers exercise review.',conditions if count >= 3 else age_rule)
    if label != 'lower':
        return defer('Higher model score; simulation deferred.',bands[0][2])
    return Check(True,float(dose/1000),'Candidate matches the course range; simulation only.',
                 (bands[0][2],age_rule))
