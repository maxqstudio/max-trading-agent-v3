"""Small CPU-first supervised regressor. Research candidate only, no promotion."""
from collections import Counter
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from backend.lite.contracts import Style
from backend.lite.orchestrator import fingerprint, FEATURE_SCHEMA

def fit_candidate(rows, *, cutoff: int, seed=42, min_train=100):
    # IDs are immutable; identical retries deduplicate, conflicting records fail.
    unique={}
    for r in rows:
        if r.action_id in unique and unique[r.action_id]!=r:
            raise ValueError("conflicting action outcome")
        unique[r.action_id]=r
    train=sorted((r for r in unique.values() if r.close_time<cutoff),key=lambda r:(r.decision_time,r.action_id))
    valid=sorted((r for r in unique.values() if r.decision_time>=cutoff),key=lambda r:(r.decision_time,r.action_id))
    if any(r.decision_time>r.open_time or r.open_time>r.close_time for r in unique.values()):
        raise ValueError("invalid outcome chronology")
    if len(train)<min_train or len({r.opportunity for r in train})<min_train or not valid or set(r.style for r in train)!=set(Style):
        return None,{"status":"INSUFFICIENT_EVIDENCE"}
    if {r.opportunity for r in train}&{r.opportunity for r in valid}:
        raise ValueError("opportunity leakage")
    x=np.asarray([r.features for r in train],dtype=float); y=np.asarray([r.net_r for r in train])
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid training values")
    counts=Counter(r.opportunity for r in train)
    weights=np.asarray([1/counts[r.opportunity] for r in train])
    model=HistGradientBoostingRegressor(max_iter=80,max_leaf_nodes=15,learning_rate=.05,
        l2_regularization=1.,early_stopping=False,random_state=seed)
    model.fit(x,y,sample_weight=weights)
    pred=model.predict(np.asarray([r.features for r in valid]))
    manifest=fingerprint([FEATURE_SCHEMA,cutoff,seed,[(r.action_id,r.features,r.net_r,r.source) for r in train]])
    return model,{"status":"RESEARCH_ONLY","dataset_id":manifest,"train_rows":len(train),
        "unique_opportunities":len(counts),"validation_rows":len(valid),
        "validation_mae":float(np.mean(np.abs(pred-np.asarray([r.net_r for r in valid]))))}
