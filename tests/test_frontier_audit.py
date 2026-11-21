import copy
import math
import pytest
from core.model import Instance


def test_pdf_chapter_audit_ignores_extraction_spacing_but_requires_all_titles():
    from experiments.audit import validate_pdf_chapters
    content={'chapters':[{'title':'第五章 预训练DEITSP的同实例实测'},
                         {'title':'第六章 总结、局限与改进方向'}]}
    text='第五章 预训练 DEITSP的同实例实测\n第六章 总结、局限与改进方向'
    validate_pdf_chapters(content,text)
    with pytest.raises(AssertionError,match='PDF缺少章节'):
        validate_pdf_chapters(content,text.splitlines()[0])


def test_postprocess_audit_checks_local_stop_and_incremental_cost():
    from experiments.audit import validate_frontier_pair
    x=Instance('square',[[0,0],[1,1],[0,1],[1,0]])
    base=dict(method='NN',seed=0,route=[0,1,2,3],length=2+2*math.sqrt(2),elapsed=.4,evaluations=1)
    post=dict(method='NN+2opt',seed=0,route=[0,2,1,3],length=4.,elapsed=.5,
        base_elapsed=.4,postprocess_seconds=.1,evaluations=16,postprocess_evaluations=15,
        metadata=dict(postprocess_termination='local_optimum',pre_postprocess_length=base['length']))
    validate_frontier_pair(x,base,post)
    bad=copy.deepcopy(post); bad['route']=base['route']; bad['length']=base['length']
    with pytest.raises(AssertionError): validate_frontier_pair(x,base,bad)
    bad=copy.deepcopy(post); bad['elapsed']=.2
    with pytest.raises(AssertionError): validate_frontier_pair(x,base,bad)
    bad=copy.deepcopy(post); bad['evaluations']=7
    with pytest.raises(AssertionError): validate_frontier_pair(x,base,bad)
