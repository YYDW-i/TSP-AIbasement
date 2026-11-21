def test_plan_has_paired_budget_and_holdout():
    from experiments.run import build_jobs,make_instances
    xs=make_instances(include_standard=False)
    jobs=build_jobs(xs,mode='quick')
    assert {j['group'] for j in jobs}>={'main_eval','main_time','sensitivity','exact','neural'}
    formal={j['instance'] for j in jobs if j['group']=='main_eval'}
    tuning={j['instance'] for j in jobs if j['group']=='sensitivity'}
    assert not formal&tuning
    eval_jobs=[j for j in jobs if j['group']=='main_eval']
    assert all(j['max_evals']==300 for j in eval_jobs)


def test_resume_rejects_changed_code_or_jobs(tmp_path):
    import json
    import pytest
    from experiments.run import validate_resume
    (tmp_path/'environment.json').write_text(json.dumps({'source_hash':'original'}))
    (tmp_path/'jobs.json').write_text(json.dumps([{'seed':0}]))
    validate_resume(tmp_path,[{'seed':0}],'original')
    with pytest.raises(ValueError): validate_resume(tmp_path,[{'seed':1}],'original')
    with pytest.raises(ValueError): validate_resume(tmp_path,[{'seed':0}],'changed')


def test_records_prefer_live_file_when_gzip_is_stale(tmp_path):
    import gzip
    from experiments.run import read_records
    (tmp_path/'raw.jsonl').write_text('{"job_id": 0}\n{"job_id": 1}\n')
    with gzip.open(tmp_path/'raw.jsonl.gz','wt') as stream: stream.write('{"job_id": 0}\n')
    assert len(read_records(tmp_path))==2
