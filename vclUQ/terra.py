"""Pinned V2 payload contract, isolated from the historical manifest loader."""
from evaluation import final_answer_judge as j

contract = """ Format constraints: preserve the historical grades and identity/contradiction rules.
Use material_conflict for contradictory and no_overlap for unrelated. Never infer a scale from
the metric name. Copy unique exact spans including adjacent units and percent signs. Percent
requires literal %, fraction requires a unitless rate in [0,1], scalar permits non-percent quantities.
Use compatible scales on both sides. For multiple values or intervals never cherry-pick a matching
endpoint. Check the requested split, metric and condition. Do not invent a match."""
def hint(c):
    if c['kind']=='row':
        return ''
    if c.get('numeric_rule'):
        return contract+' Numeric: equivalent requires numeric_candidate and paired spans. No text partial or list grades.'
    if all(isinstance(c[k],list) and c[k] for k in ('gold','prediction')):
        return contract+' Structured arrays: equivalent/partial require list_overlap with unique zero-based pairs.'
    return contract+' Text including prose enumerations: no list_overlap or numeric_candidate. Use essential_equivalence or partial minor_omission/substantial_overlap/limited_overlap. Return numeric null and matches [].'

class Judge(j.BatchCorrectnessCache):
    def payload(self, contexts):
        body=super().payload(contexts)
        c=contexts[0]
        body['instructions']+=hint(c)
        if c['kind']=='cell':
            props=body['text']['format']['schema']['properties']
            if c.get('numeric_rule'):
                allowed={'numeric_candidate','material_conflict','no_overlap'}
                props['verdict']['enum']=[v for v in props['verdict']['enum'] if v!='partial']
            elif all(isinstance(c[k],list) and c[k] for k in ('gold','prediction')):
                allowed={'list_overlap','material_conflict','no_overlap'}
            else:
                allowed=set(props['rule']['enum'])-{'list_overlap','numeric_candidate'}
            props['rule']['enum']=[r for r in props['rule']['enum'] if r in allowed]
        return body

