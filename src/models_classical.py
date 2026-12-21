"""Classical model suite of Sec. 4.1 with the hyperparameters of Appendix A.

DT, RF and XGB use library defaults. KNN uses 10 neighbours weighted by
Manhattan distance. The three SVMs use balanced class weights, C = 20 and a
maximum of 1000 iterations.
"""
import warnings

from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.multiclass import OneVsRestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from . import config as C

warnings.filterwarnings("ignore", category=ConvergenceWarning)

CLASSICAL_MODELS = ["KNN", "SVM", "SVM-RBF", "SVM-CS", "DT", "RF", "XGB"]


def make_model(name, multilabel=False):
    svm_kw = dict(C=20, class_weight="balanced", max_iter=1000)
    if name == "KNN":
        return KNeighborsClassifier(n_neighbors=10, weights="distance", metric="manhattan", n_jobs=-1)
    if name == "SVM":
        m = LinearSVC(**svm_kw, random_state=C.SEED)
    elif name == "SVM-CS":
        m = LinearSVC(multi_class="crammer_singer", **svm_kw, random_state=C.SEED)
    elif name == "SVM-RBF":
        m = SVC(kernel="rbf", cache_size=2000, random_state=C.SEED, **svm_kw)
    elif name == "DT":
        return DecisionTreeClassifier(random_state=C.SEED)
    elif name == "RF":
        return RandomForestClassifier(random_state=C.SEED, n_jobs=-1)
    elif name == "XGB":
        return XGBClassifier(random_state=C.SEED, n_jobs=-1, tree_method="hist")
    else:
        raise ValueError(name)
    # SVMs are binary/multiclass only: wrap one binary SVM per event for multilabel targets
    return OneVsRestClassifier(m, n_jobs=-1) if multilabel else m
