import joblib
import numpy as np
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier
class GBFocusClassifier:
    def __init__(self):
        self.clf=GradientBoostingClassifier(random_state=42)
    def fit(self,X:np.ndarray,y:np.ndarray):
        self.clf.fit(X,y)
    def predict_proba(self,X:np.ndarray)->np.ndarray:
        return self.clf.predict_proba(X)[:,1]
    def save(self,path:Path):
        path.parent.mkdir(parents=True,exist_ok=True)
        joblib.dump(self.clf,path.as_posix())
    def load(self,path:Path):
        self.clf=joblib.load(path.as_posix())
        return self
