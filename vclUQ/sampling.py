import benchmark
from methods import vcl_adapter as vcl
from llm import LLM
from experiments.batch_api import output_text
from deepreadUQ.table_graph import table_to_graph
from .config import DATA, MODEL, OUTPUT, LIMIT, require, fingerprint

class Capture(LLM):
    """Stop at the standard provider boundary, before any network transport."""
    def _request(self, call, payload):
        require(not hasattr(self,'body'), 'unexpected second VCL request')
        self.body = payload
        return None

def capture(record):
    task,docs = benchmark.prepare_input('aoe',record,DATA)
    client = Capture(model=MODEL,max_output_tokens=OUTPUT,max_input_tokens=10**9)
    vcl.extract(task,docs,client)
    context = vcl._context(docs)
    body = client.body
    require(context in body['input'][-1]['content'], 'VCL full context changed')
    require(body == LLM(model=MODEL).text_request(body['input'],OUTPUT), 'Batch parity')
    return task,context,body

def item(plan,q,stage,i,body):
    return dict(slot=fingerprint([plan,q,stage,i,1,fingerprint(body)]),
                body=body,max_input_tokens=LIMIT)

def parse(task,receipt):
    state = receipt.get('status','rejected')
    if any(c.get('type')=='refusal' for x in receipt.get('output',[]) for c in x.get('content',[])):
        state='refusal'
    if state=='completed':
        status,pred,error = benchmark.parse_prediction(task,output_text(receipt))
    else:
        status,pred,error='not_parsed',None,state
    return dict(provider=state,parsing=status,prediction=pred,error=error,
                usage=receipt.get('usage'),response=receipt)

def valid(samples):
    return sorted(i for i,s in samples.items() if s['prediction'] is not None)

def select(samples):
    return next(iter(valid(samples)),None)

def graph(record,pred):
    require(pred is not None,'failed sample')
    return table_to_graph(pred,record['task'],[c['name'] for c in record['table_schema']['columns']],
                          representation='normalized',query=record['query'])
