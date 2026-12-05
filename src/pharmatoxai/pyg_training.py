"""Native graph regression using shared QSAR loss and AD functions."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin


class PyGRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, smiles_col="SMILES", hidden_dim=128, layers=3, dropout=0.2,
                 epochs=40, batch_size=32, learning_rate=0.001, random_state=42,
                 device="cpu", loss="mse", aca_config=None, batch_strategy="random",
                 graph_col="graph"):
        self.smiles_col = smiles_col
        self.hidden_dim = hidden_dim
        self.layers = layers
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.device = device
        self.loss = loss
        self.aca_config = aca_config
        self.batch_strategy = batch_strategy
        self.graph_col = graph_col

    def _smiles(self, X):
        if isinstance(X, pd.DataFrame):
            return X[self.smiles_col].tolist()
        if isinstance(X, str):
            return [X]
        return list(X)

    def _graphs(self, X):
        # Reuse externally validated graphs without mutating cached labels.
        if isinstance(X, pd.DataFrame) and self.graph_col in X.columns:
            from torch_geometric.data import Data
            graphs = X[self.graph_col].tolist()
            smiles = self._smiles(X)
            if any(not isinstance(g, Data) or getattr(g, "smiles", None) != s
                   for g, s in zip(graphs, smiles)):
                raise ValueError("Cached graphs must be PyG Data aligned with SMILES")
            return [g.clone() for g in graphs]
        from pharmatoxai.graph_featurization import featurize_pyg
        return featurize_pyg(self._smiles(X))

    def fit(self, X, y):
        import torch
        from torch_geometric.loader import DataLoader
        from pharmatoxai.nn_training import set_seed
        from pharmatoxai.pyg_models import MolecularGNN
        from pharmatoxai.contrastive_learning import activity_contrastive_loss, morgan_fingerprints
        from pharmatoxai.cliff_sampling import AnalogueBatchSampler

        if self.loss not in ("mse", "aca") or self.batch_strategy not in ("random", "analogue"):
            raise ValueError("Invalid loss or batch strategy")
        if self.aca_config and self.loss != "aca":
            raise ValueError("aca_config requires ACA")
        if self.epochs < 1 or self.batch_size < 1 or self.layers < 1:
            raise ValueError("Positive epochs, batch size and layers required")
        if isinstance(X, pd.DataFrame) and isinstance(y, pd.Series) and not X.index.equals(y.index):
            raise ValueError("X and y indices differ")
        for name in ('ad_thresholds_', 'ad_artifacts_'):
            self.__dict__.pop(name, None)
        set_seed(self.random_state)
        graphs = self._graphs(X)
        y = np.asarray(y, dtype=float).reshape(-1)
        if not graphs or len(graphs) != len(y) or not np.isfinite(y).all():
            raise ValueError("Expected nonempty graphs and aligned finite targets")
        cfg = dict(self.aca_config or {})
        structural = cfg.pop("structural", False)
        if structural and self.loss != "aca":
            raise ValueError("Structural loss requires ACA")
        fps = morgan_fingerprints(self._smiles(X)) if structural or self.batch_strategy == "analogue" else None
        for i, g in enumerate(graphs):
            g.y = torch.tensor([y[i]], dtype=torch.float32)
            if structural:
                g.fp = torch.from_numpy(fps[i:i+1])
        if self.batch_strategy == "analogue":
            loader = DataLoader(graphs, batch_sampler=AnalogueBatchSampler(fps, self.batch_size, self.random_state))
        else:
            loader = DataLoader(graphs, batch_size=self.batch_size, shuffle=True)
        self.model_ = MolecularGNN(hidden_dim=self.hidden_dim, layers=self.layers,
                                   dropout=self.dropout).to(self.device)
        opt = torch.optim.AdamW(self.model_.parameters(), lr=self.learning_rate)
        self.history_ = []
        for epoch in range(self.epochs):
            self.model_.train()
            total = 0.0
            triplets = 0
            for batch in loader:
                batch = batch.to(self.device)
                opt.zero_grad()
                pred, z = self.model_(batch, return_embeddings=True)
                if self.loss == "aca":
                    loss, _, _, count = activity_contrastive_loss(
                        pred, batch.y, z, fingerprints=batch.fp if structural else None, **cfg)
                    triplets += count
                else:
                    loss = torch.nn.functional.mse_loss(pred, batch.y)
                loss.backward()
                opt.step()
                total += float(loss.detach()) * batch.num_graphs
            self.history_.append({"epoch": epoch+1, "loss": total/len(graphs), "triplets": triplets})
        self.training_smiles_ = tuple(self._smiles(X))
        self.model_.cpu()
        self.model_.eval()
        self.feature_names_in_ = np.asarray([self.smiles_col], dtype=object)
        return self

    def _forward(self, X, embeddings=False):
        import torch
        from torch_geometric.loader import DataLoader
        from sklearn.utils.validation import check_is_fitted
        check_is_fitted(self, "model_")
        graphs = self._graphs(X)
        self.model_.eval()
        out = []
        with torch.no_grad():
            for batch in DataLoader(graphs, batch_size=self.batch_size):
                pred, z = self.model_(batch, return_embeddings=True)
                out.append((z if embeddings else pred).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, self.hidden_dim) if embeddings else (0,))

    def predict(self, X):
        return self._forward(X)

    def transform(self, X):
        return self._forward(X, embeddings=True)

    def embedding_frame(self, X):
        return pd.DataFrame(self.transform(X), index=X.index if isinstance(X, pd.DataFrame) else None,
                            columns=[f"gnn_{i}" for i in range(self.hidden_dim)])

    def fit_ad(self, X_train, **kwargs):
        from pharmatoxai.evaluation import applicability_domain
        if tuple(self._smiles(X_train)) != self.training_smiles_:
            raise ValueError('AD reference must match fitted training molecules in order')
        z = self.embedding_frame(X_train)
        _, self.ad_thresholds_, self.ad_artifacts_ = applicability_domain(z, z, **kwargs)
        return self

    def predict_ad(self, X):
        from pharmatoxai.evaluation import applicability_domain_from_artifacts
        return applicability_domain_from_artifacts(self.embedding_frame(X), self.ad_thresholds_, self.ad_artifacts_)


    def explain_embeddings(self, X_train, X):
        """Exact interventional SHAP for the linear head, not atom attribution."""
        import shap
        if tuple(self._smiles(X_train)) != self.training_smiles_:
            raise ValueError("SHAP background must match fitted training molecules")
        background = self.transform(X_train).mean(axis=0)
        z = self.embedding_frame(X)
        w = self.model_.head.weight.detach().cpu().numpy().reshape(-1)
        b = float(self.model_.head.bias.detach().cpu().item())
        return shap.Explanation(values=(z.to_numpy()-background)*w,
                                base_values=np.full(len(z), b+background@w),
                                data=z.to_numpy(), feature_names=list(z.columns))

    def explain_atoms(self, smiles, steps=32):
        """Integrated gradients of atom and directed bond features; zero baseline."""
        import torch
        from torch_geometric.data import Batch
        from rdkit import Chem
        if steps < 1:
            raise ValueError("steps must be positive")
        data = Batch.from_data_list(self._graphs([smiles]))
        self.model_.eval()
        x, e = data.x.detach(), data.edge_attr.detach()
        gx, ge = torch.zeros_like(x), torch.zeros_like(e)
        with torch.enable_grad():
            for t in torch.linspace(0, 1, steps+1):
                data.x = (x*t).requires_grad_()
                data.edge_attr = (e*t).requires_grad_()
                p = self.model_(data).sum()
                dx, de = torch.autograd.grad(p, (data.x, data.edge_attr), allow_unused=True)
                weight = 0.5 if t.item() in (0., 1.) else 1.
                if dx is not None:
                    gx += weight*dx
                if de is not None:
                    ge += weight*de
        atom = (x*gx/steps).sum(1).detach().numpy()
        directed = (e*ge/steps).sum(1).detach().numpy()
        data.x, data.edge_attr = torch.zeros_like(x), torch.zeros_like(e)
        with torch.no_grad():
            baseline = float(self.model_(data).item())
        prediction = float(self.predict([smiles])[0])
        mol = Chem.MolFromSmiles(smiles)
        return {"atoms": pd.DataFrame({"atom_index": range(len(atom)),
                                       "element": [a.GetSymbol() for a in mol.GetAtoms()],
                                       "attribution": atom}),
                "bonds": pd.DataFrame({"bond_index": range(len(directed)//2),
                                       "attribution": directed.reshape(-1,2).sum(1)}),
                "prediction": prediction, "baseline": baseline,
                "completeness_error": prediction-baseline-float(atom.sum()+directed.sum())}
