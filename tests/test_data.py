from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]

@pytest.mark.parametrize('name,opt',[('eil51',426),('berlin52',7542),('kroA100',21282)])
def test_official_optimal_tour_with_shared_evaluator(name,opt):
    from core.model import load_tsplib,tour_length
    from data.verify import verify
    assert any(r['instance']==name and r['verified_optimum']==opt for r in verify())
    x=load_tsplib(ROOT/'data'/f'{name}.tsp',opt)
    route=[]
    for token in (ROOT/'data'/f'{name}.opt.tour').read_text().split('TOUR_SECTION')[1].split():
        if token in ('-1','EOF'): break
        route.append(int(token)-1)
    assert tour_length(x.dist,route)==opt
