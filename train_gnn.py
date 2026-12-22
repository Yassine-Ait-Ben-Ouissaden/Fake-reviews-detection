"""Classification d'avis (0 = reel, 1 = fake) avec GraphSAGE sur YelpChi.

Installation : pip install torch scipy scikit-learn
Usage        : python prepare_data.py (une seule fois), puis python train_gnn.py
Chaque noeud est un avis. Trois relations relient les avis :
  R-U-R meme utilisateur | R-T-R meme produit, meme mois | R-S-R meme produit, meme note

Le decoupage vient de data/splits.json : ce script ne cree jamais le sien.
Les 20 avis de demo ne sont utilises nulle part ici, meme pas dans le graphe.
"""
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.io import loadmat
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)
from sklearn.preprocessing import StandardScaler

RELATIONS = ["net_rur", "net_rtr", "net_rsr"]
SEED, EPOCHS, HIDDEN, LR = 42, 600, 64, 0.01
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = Path(__file__).parent
LOG = []  # lignes affichees, recopiees a la fin dans results.txt


def log(text):
    print(text, flush=True)
    LOG.append(text)


def mean_adj(a):
    """Matrice creuse normalisee par ligne : A @ x = moyenne des voisins."""
    a = sp.csr_matrix(a, dtype=np.float32)
    deg = np.asarray(a.sum(1)).ravel()
    a = (sp.diags(1.0 / np.maximum(deg, 1)) @ a).tocoo()
    idx = torch.from_numpy(np.vstack([a.row, a.col]).astype(np.int64))
    val = torch.from_numpy(a.data.astype(np.float32))
    # format CSR : meme calcul que COO, environ 2 fois plus rapide sur CPU
    return torch.sparse_coo_tensor(idx, val, a.shape).coalesce().to_sparse_csr().to(DEVICE)


class SAGELayer(nn.Module):
    """h = W0.x + somme sur les relations de Wr.moyenne(voisins)"""
    def __init__(self, d_in, d_out, n_rel):
        super().__init__()
        self.own = nn.Linear(d_in, d_out)
        self.rel = nn.ModuleList(nn.Linear(d_in, d_out, bias=False) for _ in range(n_rel))

    def forward(self, x, adjs):
        return self.own(x) + sum(l(torch.sparse.mm(a, x)) for l, a in zip(self.rel, adjs))


class GraphSAGE(nn.Module):
    def __init__(self, d_in, d_hid, n_rel):
        super().__init__()
        self.c1, self.c2 = SAGELayer(d_in, d_hid, n_rel), SAGELayer(d_hid, d_hid, n_rel)
        self.out = nn.Linear(d_hid, 1)

    def forward(self, x, adjs):
        x = F.dropout(F.relu(self.c1(x, adjs)), 0.3, self.training)
        x = F.relu(self.c2(x, adjs))
        return self.out(x).squeeze(-1)


def best_threshold(y, p):
    """Seuil qui maximise le F1 de la classe fake (appele sur la validation)."""
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
    return float(th[f1[:-1].argmax()])


def report(name, y, p, th):
    pred = (p >= th).astype(int)
    log(f"\n{name}\n  AUC={roc_auc_score(y, p):.3f}  AP={average_precision_score(y, p):.3f}"
        f"  F1(fake)={f1_score(y, pred):.3f}  F1-macro={f1_score(y, pred, average='macro'):.3f}")
    log("  Confusion [[reel ok, reel->fake], [fake rate, fake ok]] : "
        f"{confusion_matrix(y, pred).tolist()}")


def main():
    torch.manual_seed(SEED)
    m = loadmat(ROOT / "YelpChi.mat")
    X = m["features"]
    X = np.asarray(X.todense() if sp.issparse(X) else X, dtype=np.float32)
    y = m["label"].ravel().astype(int)
    A = [sp.csr_matrix(m[r]) for r in RELATIONS]

    # Decoupage unique, cree par prepare_data.py
    splits = json.loads((ROOT / "data" / "splits.json").read_text())
    tr, va, te, demo = (np.array(splits[k]) for k in ("train", "val", "test", "demo"))
    tv = np.concatenate([tr, va])      # graphe de validation : train + validation
    ev = np.concatenate([tr, va, te])  # graphe d'evaluation : tout sauf la demo
    assert len(np.unique(ev)) == len(ev) and not np.isin(demo, ev).any()
    for nom, ids in (("train", tr), ("validation", va), ("test", te)):
        log(f"{nom:<10} : {len(ids):5d} avis, {y[ids].mean():.2%} fake")
    log(f"Appareil : {DEVICE}")

    # Moyenne et ecart-type calcules sur le train seulement
    scaler = StandardScaler().fit(X[tr])
    X = scaler.transform(X).astype(np.float32)

    # Mode inductif : l'entrainement ne voit que les avis de train et leurs liens
    n_tr = len(tr)
    adj_tr = [mean_adj(a[tr][:, tr]) for a in A]
    adj_tv = [mean_adj(a[tv][:, tv]) for a in A]
    t = lambda z: torch.tensor(z, dtype=torch.float32, device=DEVICE)
    Xtr, Xtv, ytr = t(X[tr]), t(X[tv]), t(y[tr])

    model = GraphSAGE(X.shape[1], HIDDEN, len(A)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=5e-4)
    w = t((y[tr] == 0).sum() / (y[tr] == 1).sum())  # compense le desequilibre
    best, best_ep, state, th = -1, 0, None, .5
    for ep in range(1, EPOCHS + 1):
        model.train(); opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(Xtr, adj_tr), ytr, pos_weight=w)
        loss.backward(); opt.step()
        if ep % 10 == 0:
            model.eval()
            with torch.no_grad():
                p = torch.sigmoid(model(Xtv, adj_tv))[n_tr:].cpu().numpy()
            ap = average_precision_score(y[va], p)
            log(f"epoch {ep:3d}  loss={loss.item():.3f}  AP val={ap:.3f}")
            if ap > best:
                best, best_ep, th = ap, ep, best_threshold(y[va], p)
                state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    log(f"\nMeilleure epoque : {best_ep} (AP val={best:.3f}), seuil={th:.3f}")

    # Evaluation finale : epoque et seuil sont deja choisis, on ne change plus rien.
    # Les avis de test rejoignent le graphe seulement maintenant, sans leur label.
    model.load_state_dict(state); model.eval()
    adj_ev = [mean_adj(a[ev][:, ev]) for a in A]
    with torch.no_grad():
        p = torch.sigmoid(model(t(X[ev]), adj_ev))[len(tv):].cpu().numpy()
    report("GraphSAGE (test)", y[te], p, th)

    # Reference sans graphe : montre ce que le graphe apporte reellement
    gb = HistGradientBoostingClassifier(random_state=SEED).fit(X[tr], y[tr])
    th_gb = best_threshold(y[va], gb.predict_proba(X[va])[:, 1])
    report("Gradient boosting sans graphe (test)", y[te], gb.predict_proba(X[te])[:, 1], th_gb)

    torch.save({"model": state, "seuil": th, "mean": torch.tensor(scaler.mean_),
                "scale": torch.tensor(scaler.scale_), "hidden": HIDDEN,
                "relations": RELATIONS}, ROOT / "model.pt")
    np.savetxt(ROOT / "predictions_test.csv", np.c_[te, y[te], p, p >= th], delimiter=",",
               header="id_avis,vrai_label,proba_fake,prediction", comments="",
               fmt=["%d", "%d", "%.4f", "%d"])
    (ROOT / "results.txt").write_text("\n".join(LOG) + "\n", encoding="utf-8")
    print("\nFichiers crees : model.pt, results.txt, predictions_test.csv")


if __name__ == "__main__":
    main()
