"""最终原始路径、预算、汇总、字数与交付文件审计。"""
import hashlib
import gzip
import json
from pathlib import Path
import numpy as np
from core.model import tour_length,valid_route
from experiments.run import make_instances,read_records

ROOT=Path(__file__).resolve().parents[1]


def validate_pdf_chapters(content,text):
    # Word/PDF extraction inserts spaces at Chinese/Latin font boundaries.
    compact=''.join(text.split())
    for chapter in content['chapters']:
        assert ''.join(chapter['title'].split()) in compact,'PDF缺少章节：'+chapter['title']


def validate_record(instance,r):
    assert valid_route(r['route'],instance.n),'非法路径'
    assert abs(tour_length(instance.dist,r['route'])-r['length'])<1e-7,'路径长度不一致'
    assert 0<r['evaluations']<=r['max_evals'],'评价预算不一致'


def validate_frontier_pair(instance,base,post):
    assert post['method']==base['method']+'+2opt' and post['seed']==base['seed']
    assert valid_route(post['route'],instance.n)
    assert abs(tour_length(instance.dist,post['route'])-post['length'])<1e-7
    assert post['length']<=base['length']+1e-9
    assert abs(post['base_elapsed']-base['elapsed'])<1e-8
    assert abs(post['elapsed']-base['elapsed']-post['postprocess_seconds'])<1e-7
    assert post['evaluations']==base['evaluations']+post['postprocess_evaluations']
    assert post['metadata']['postprocess_termination']=='local_optimum'
    route=post['route']; d=instance.dist
    for i in range(1,instance.n-1):
        for j in range(i+1,instance.n):
            a,b,c,e=route[i-1],route[i],route[j],route[(j+1)%instance.n]
            assert d[a,c]+d[b,e]-d[a,b]-d[c,e]>=-1e-9,'声称局部停止但还有改进交换'


def audit_frontier(directory):
    import pandas as pd
    from core.model import Instance
    directory=Path(directory)
    jobs=json.loads((directory/'jobs.json').read_text(encoding='utf-8'))
    assert jobs['status']=='complete'
    rows=read_records(directory)
    assert len(rows)==jobs['completed_runs']==len(jobs['planned_runs'])==560
    if (directory/'raw.jsonl').exists():
        assert gzip.decompress((directory/'raw.jsonl.gz').read_bytes())==(directory/'raw.jsonl').read_bytes()
    values=json.loads((directory/'instances.json').read_text(encoding='utf-8'))
    xs={r['id']:Instance(r['name'],r['coords'],r['distance_rule']) for r in values}
    refs={r['instance_id']:r for r in json.loads((directory/'reference.json').read_text(encoding='utf-8'))}
    assert len(xs)==len(refs)==20
    for identifier,r in refs.items():
        assert r['metadata']['optimal'] and r['metadata']['status']==0 and r['metadata']['mip_gap']<=1e-8
        assert valid_route(r['route'],20) and abs(tour_length(xs[identifier].dist,r['route'])-r['length'])<1e-7
        assert abs(r['metadata']['bound']-r['length'])<1e-6
    lookup={(r['instance_id'],r['method'],r['seed']):r for r in rows}
    assert len(lookup)==len(rows)
    for r in rows:
        x=xs[r['instance_id']]; optimum=refs[r['instance_id']]['length']
        assert valid_route(r['route'],20) and abs(tour_length(x.dist,r['route'])-r['length'])<1e-7
        assert abs(r['gap_pct']-100*(r['length']/optimum-1))<1e-7
        assert r['length']>=optimum-1e-7 and r['valid'] and r['closed']
        if r['method'].endswith('+2opt'):
            base=lookup[r['instance_id'],r['method'][:-5],r['seed']]
            validate_frontier_pair(x,base,r)
        elif r['method'].startswith('DEITSP'):
            assert r['metadata']['checkpoint_loaded'] and r['metadata']['inference_executed']
            assert r['metadata']['device'].startswith('cuda')
            assert r['candidate_count']==r['steps']+1==r['evaluations']
    summary=pd.read_csv(directory/'summary.csv')
    instances=pd.read_csv(directory/'instance_summary.csv')
    for _,s in summary.iterrows():
        rs=[r for r in rows if r['method']==s['method']]
        grouped=[[r for r in rs if r['instance_id']==i] for i in xs]
        assert all(grouped) and s['n_instances']==20
        means=[np.mean([r['gap_pct'] for r in g]) for g in grouped]
        assert abs(np.mean(means)-s['mean_gap_pct'])<1e-9
        assert abs(np.std(means,ddof=1)-s['std_gap_pct'])<1e-9
    for _,p in pd.read_csv(directory/'paired.csv').iterrows():
        a=instances[instances.method==p['lhs']].set_index('instance_id')
        b=instances[instances.method==p['rhs']].set_index('instance_id')
        assert len(a)==len(b)==p['n_instances']==20
        assert abs((a.mean_gap_pct-b.mean_gap_pct).mean()-p['mean_gap_difference_pct'])<1e-9
    return dict(records=len(rows),independent_instances=20,all_valid=True,optimal_certificates=20,
        postprocess_local_stop_checked=280,raw_sha256=hashlib.sha256((directory/'raw.jsonl.gz').read_bytes()).hexdigest(),
        gpu=jobs['model_metadata']['device_name'],checkpoint_sha256=jobs['model_metadata']['checkpoint_sha256'])


def audit():
    import pandas as pd
    from docx import Document
    from report.build import count_body_han
    from pypdf import PdfReader
    xs=make_instances(); output={}
    for mode in ['full','validation']:
        directory=ROOT/'results'/mode; records=read_records(directory)
        assert all(r['status']=='ok' for r in records),'正式结果含失败运行'
        assert len({r['job_id'] for r in records})==len(records),'重复job_id'
        planned=json.loads((directory/'jobs.json').read_text(encoding='utf-8'))
        assert len(planned)==len(records),'遗漏运行'
        for r in records: validate_record(xs[r['instance']],r)
        if mode=='full':
            summary=pd.read_csv(directory/'summary.csv')
            for _,s in summary.iterrows():
                rs=[r for r in records if r['group']==s['group'] and r['instance']==s['instance'] and r['algorithm']==s['algorithm'] and json.dumps(r['params'],sort_keys=True)==s['params']]
                assert len(rs)==s['n_runs']
                assert abs(np.mean([r['length'] for r in rs])-s['mean'])<1e-7
        output[mode]=dict(records=len(records),all_valid=True,raw_sha256=hashlib.sha256((directory/'raw.jsonl.gz').read_bytes()).hexdigest())
    output['frontier_compare']=audit_frontier(ROOT/'results/frontier_compare')
    content=json.loads((ROOT/'report/content.json').read_text(encoding='utf-8')); han=count_body_han(content)
    assert 5000<=han<=6000,f'正文汉字{han}不在要求内'
    docx=ROOT/'report/学号待填写+姓名待填写+实践作业.docx'; pdf=docx.with_suffix('.pdf')
    assert docx.stat().st_size>10000 and pdf.stat().st_size>10000
    reader=PdfReader(pdf); text=''.join(p.extract_text() for p in reader.pages)
    validate_pdf_chapters(content,text)
    for forbidden in ['NotImplementedError','Traceback','TODO']: assert forbidden not in text
    blocks=[b for ch in content['chapters'] for section in [ch,*ch.get('sections',[])] for b in section.get('blocks',[])]
    figures=sum(b.get('type')=='figure' for b in blocks)
    tables=sum(b.get('type')=='table' for b in blocks)
    equations=sum(b.get('type')=='equation' for b in blocks)
    document=Document(docx)
    assert len(document.inline_shapes)==figures and len(document.tables)==tables
    assert len(document.element.xpath('//m:oMath'))==equations
    assert all((ROOT/b['path']).is_file() for b in blocks if b.get('type')=='figure')
    output.update(body_han=han,pdf_pages=len(reader.pages),figures=figures,tables=tables,equations=equations,
        content_sha256=hashlib.sha256((ROOT/'report/content.json').read_bytes()).hexdigest(),
        report_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [docx,pdf]})
    (ROOT/'results/final-audit.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(output,ensure_ascii=False,indent=2)); return output


if __name__=='__main__': audit()
