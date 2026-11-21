from pathlib import Path
import numpy as np
import pytest

REPO=Path(__file__).resolve().parents[1]/'frontier/vendor/DEITSP'


@pytest.mark.skipif(not REPO.exists(),reason='下载官方固定源码后执行适配验证')
def test_official_numpy_decode_preserves_closed_permutation():
    from frontier.deitsp import decode_heatmaps
    from core.model import valid_route,tour_length,Instance
    coords=np.array([[0,0],[1,0],[1,1],[0,1]],float)
    heat=np.full((2,4,4),.01)
    for i in range(4): heat[:,i,(i+1)%4]=1
    routes,counts=decode_heatmaps(coords,heat,REPO)
    assert len(routes)==2 and all(valid_route(r,4) for r in routes)
    x=Instance('square',coords)
    assert all(tour_length(x.dist,r)==4 for r in routes)
    assert all(c>0 for c in counts)


@pytest.mark.skipif(not REPO.exists(),reason='需官方源码')
def test_decode_rejects_nonfinite_or_wrong_shape():
    from frontier.deitsp import decode_heatmaps
    for heat in [np.ones((2,3,3)),np.full((1,4,4),np.nan)]:
        with pytest.raises(ValueError): decode_heatmaps(np.zeros((4,2)),heat,REPO)


def test_checkpoint_mapping_is_strict_not_random_initialization():
    from frontier.deitsp import checkpoint_model_state,model_dimensions
    state={'model.node_embed.weight':np.zeros((256,256)),
           'model.layers.0.attention.test':np.zeros(1),
           'model.layers.5.attention.test':np.zeros(1),
           'model.out.2.weight':np.zeros((2,256,1,1))}
    mapped=checkpoint_model_state({'state_dict':state})
    assert 'node_embed.weight' in mapped
    assert model_dimensions(mapped)==(6,256,2)
    with pytest.raises(ValueError): checkpoint_model_state({'state_dict':{'unrelated':np.zeros(2)}})


@pytest.mark.skipif(not REPO.exists(),reason='需官方源码')
def test_source_files_match_pinned_git_blobs():
    from frontier.deitsp import verify_upstream
    info=verify_upstream(REPO)
    assert info['commit']=='d6f128b6d94835f6da8eec2a4d55a540af32aeb2'
    assert len(info['verified_files'])==3
