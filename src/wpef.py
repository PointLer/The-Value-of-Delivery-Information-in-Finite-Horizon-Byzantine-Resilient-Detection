"""Accepted WPEF: the detector reads only labels and deadline ID availability."""
import numpy as np

CONTRACT=dict(detector_name='WPEF',wpef_erasure_rule='deadline_missing_only',
              group_assignment='fixed_public_bfs_source_partition',cross_group_recovery=False,
              source_deduplication='one_vote_per_authenticated_source_id',tie_rule='sink_following')

def predict(labels,available,members):
    """One column per authenticated source ID; duplicates never enter the input."""
    labels=np.asarray(labels,dtype=np.int16)
    score=2*labels[:,0]-1
    for sources in members.values():
        complete=available[:,sources].all(axis=1)
        score+=np.where(complete,(2*labels[:,sources]-1).sum(axis=1),0)
    return np.where(score==0,labels[:,0],score>0).astype(np.int8)
