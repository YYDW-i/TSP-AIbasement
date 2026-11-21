"""最终原始路径、预算、汇总、字数与交付文件审计。"""
import hashlib
import json
from pathlib import Path
import numpy as np
from core.model import tour_length,valid_route
from experiments.run import make_instances,read_records

ROOT=Path(__file__).resolve().parents[1]


def validate_record(instance,r):
    assert valid_route(r['route'],instance.n),'非法路径'
    assert abs(tour_length(instance.dist,r['route'])-r['length'])<1e-7,'路径长度不一致'
    assert 0<r['evaluations']<=r['max_evals'],'评价预算不一致'


def audit():
    import pandas as pd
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
    content=json.loads((ROOT/'report/content.json').read_text(encoding='utf-8')); han=count_body_han(content)
    assert 5000<=han<=6000,f'正文汉字{han}不在要求内'
    docx=ROOT/'report/学号待填写+姓名待填写+实践作业.docx'; pdf=docx.with_suffix('.pdf')
    assert docx.stat().st_size>10000 and pdf.stat().st_size>10000
    reader=PdfReader(pdf); text=''.join(p.extract_text() for p in reader.pages)
    for chapter in content['chapters']: assert chapter['title'] in text,'PDF缺少章节'
    for forbidden in ['NotImplementedError','Traceback','TODO']: assert forbidden not in text
    output.update(body_han=han,pdf_pages=len(reader.pages),figures=len(list((ROOT/'figures/full').glob('*.png'))),report_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [docx,pdf]})
    (ROOT/'results/final-audit.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(output,ensure_ascii=False,indent=2)); return output


if __name__=='__main__': audit()
