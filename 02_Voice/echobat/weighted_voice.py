"""Team RBF SVC, fitted only from public features and confirmed enrollment WAVs."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from .directions import features,probabilities,weights
from .mic_prefs import store
PUBLIC=Path(__file__).resolve().parents[1]/'models/public_mfcc.npz'

@lru_cache(maxsize=1)
def public_ids():
    with np.load(PUBLIC,allow_pickle=False) as f:
        return frozenset(f['hashes'].tolist())

def load_model(file):
    with np.load(file,allow_pickle=False) as f:
        m={k:f[k] for k in f.files}
    if (int(m['folds'])!=3 or not np.array_equal(m['labels'],weights()['labels'])
            or not np.isfinite(probabilities(np.zeros(26),m)).all()):
        raise ValueError('Bad SVM profile')
    return m

def build(folder,personal,words,seen):
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.svm import SVC
    from threadpoolctl import threadpool_limits
    with np.load(PUBLIC,allow_pickle=False) as f:
        public,labels=f['X'],f['labels']
        if set(f['hashes'].tolist()) & seen:raise ValueError('Duplicate public input')
    X=np.vstack((public,personal))
    y=np.r_[labels,np.array(words)]
    sw=np.r_[np.ones(len(public)),np.full(len(words),100.)]
    model=Pipeline([('scaler',StandardScaler()),('svm',CalibratedClassifierCV(
        estimator=SVC(kernel='rbf',C=100,gamma=.1,random_state=42),
        method='sigmoid',cv=3))])
    with threadpool_limits(limits=1):
        model.fit(X,y,svm__sample_weight=sw)
        scale,svc=model[0],model[1]
        m=dict(labels=model.classes_,mean=scale.mean_,std=scale.scale_,folds=3,threshold=.5)
        for i,cc in enumerate(svc.calibrated_classifiers_):
            v=cc.estimator
            for k,a in dict(sv=v.support_vectors_,coef=v.dual_coef_,bias=v.intercept_,
                    gamma=v._gamma,count=v.n_support_,sigmoid=[[c.a_,c.b_] for c in cc.calibrators]).items():
                m[str(i)+k]=np.array(a)
        # Check the safe array-only export, never deserialize executable estimators.
        np.savez_compressed(folder/'weighted.npz',**m)
        exported=load_model(folder/'weighted.npz')
        probe=np.vstack((public[::250],personal))
        delta=float(np.max(np.abs(model.predict_proba(probe)-np.array([probabilities(x,exported) for x in probe]))))
        if not np.isfinite(delta) or delta>1e-4:raise ValueError('SVM export mismatch')
    store(folder/'train.json',dict(hashes=sorted(seen),method='RBF SVM',public=len(public),
          personal=len(words),personal_weight=100,C=100,gamma=.1,cv=3,export_max_delta=delta))
    return exported

