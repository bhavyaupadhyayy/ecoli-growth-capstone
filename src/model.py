"""Ran's genes-traits-environment model, refit with alternating ridge least squares.

prediction_i = sum_k (G x_i)_k * (E y_i)_k
  x_i = standardized gene expression (+ constant 1)   -> G is k x (p+1)
  y_i = environment one-hots (strain, medium, treatment) (+ constant 1) -> E is k x (q+1)

Holding E fixed the model is linear in G, and vice versa, 
so for ALS, each half-step is an exact ridge regression. 
The G step is solved in dual form (kernel trick) because
p (genes) >> n (samples): K_ij = (x_i . x_j) * (a_i . a_j) with a_i = E y_i.

For the pytorch model, we learn both matrices at once using full gradient descent
"""
import numpy as np
import pandas as pd
import torch
from torch import nn


def load(path, mg1655_only=False):
    d = pd.read_csv(path, low_memory=False)
    if mg1655_only:
        d = d[d["Strain"] == "MG1655"].reset_index(drop=True)
    c = list(d.columns)
    blk = lambda a, b: d.iloc[:, c.index(a) + 1:c.index(b)]
    X = blk("Gene_Start", "Gene_End").apply(pd.to_numeric, errors="coerce").fillna(0).values
    Y = pd.concat([blk("Strain_Start", "Strain_End"), blk("Medium_Start", "Medium_End"),
                   blk("Treatment_Start", "Treatment_End")], axis=1)
    Y = Y.apply(pd.to_numeric, errors="coerce").fillna(0).values
    y = d["Growth.rate..1.h."].astype(float).values
    return d, X, Y, y


class BilinearALS:
    def __init__(self, k=1, lam_g=10.0, lam_e=1.0, n_iter=50, log_target=False, seed=0):
        self.k, self.lam_g, self.lam_e = k, lam_g, lam_e
        self.n_iter, self.log_target, self.seed = n_iter, log_target, seed

    def _prep_x(self, X):
        Z = (X - self.mu) / self.sd
        return np.hstack([Z / np.sqrt(Z.shape[1]), np.ones((len(Z), 1))])

    def fit(self, X, Y, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-8
        Xa = self._prep_x(X)
        Ya = np.hstack([Y, np.ones((len(Y), 1))])
        t = np.log(y) if self.log_target else y
        self.t_mean = t.mean()
        t = t - self.t_mean
        n, p = Xa.shape
        q = Ya.shape[1]
        rng = np.random.default_rng(self.seed)
        E = rng.normal(size=(self.k, q))
        E /= np.linalg.norm(E, axis=1, keepdims=True)
        Kx = Xa @ Xa.T
        prev = np.inf
        for _ in range(self.n_iter):
            A = Ya @ E.T                                   # n x k
            K = Kx * (A @ A.T)
            alpha = np.linalg.solve(K + self.lam_g * np.eye(n), t)
            G = (A * alpha[:, None]).T @ Xa                # k x p
            B = Xa @ G.T                                   # n x k
            F = (B[:, :, None] * Ya[:, None, :]).reshape(n, -1)
            e = np.linalg.solve(F.T @ F + self.lam_e * np.eye(F.shape[1]), F.T @ t)
            E = e.reshape(self.k, q)
            s = np.linalg.norm(E, axis=1, keepdims=True) + 1e-12
            E, G = E / s, G * s                            # fix scale: unit-norm E rows
            resid = t - np.sum((Xa @ G.T) * (Ya @ E.T), axis=1)
            loss = resid @ resid + self.lam_g * np.sum(G**2) + self.lam_e * np.sum(E**2)
            if abs(prev - loss) < 1e-8 * max(1, prev):
                break
            prev = loss
        self.G, self.E = G, E
        return self

    def predict(self, X, Y):
        Xa = self._prep_x(X)
        Ya = np.hstack([Y, np.ones((len(Y), 1))])
        t = np.sum((Xa @ self.G.T) * (Ya @ self.E.T), axis=1) + self.t_mean
        return np.exp(t) if self.log_target else t


class BilinearGD(nn.Module):
    """Same Bilinear Model but trained with Gradient Descent"""
    def __init__(
            self, num_traits, seed=0,
            gene_regularization=10.0, env_regularization=1.0,
            learning_rate=1e-3, max_epochs=1000,
            gradient_tolerance=1e-6,
            log_target=False, device=None
        ):
        super().__init__()
        self.num_traits = num_traits
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed

        self.gene_regularization = gene_regularization
        self.env_regularization = env_regularization
        self.learning_rate = learning_rate
        self.max_epochs = max_epochs
        self.log_target = log_target
        self.gradient_tolerance = gradient_tolerance
        
        self.loss_history = None
        self.target_mean = None
        self.gene_mean = None
        self.gene_std = None
        self.G = None
        self.E = None

    def forward(self, gene_features, env_features):
        """Calculate bilinear predictions."""
        assert self.G is not None and self.E is not None, "G and E must not be None"
        projected_genes = self.G @ gene_features
        projected_env = self.E @ env_features
        predictions = (projected_genes * projected_env).sum(dim=1)
        return predictions

    def _loss(self, predictions, targets):
        """Calculate prediction error and L2 regularization."""
        assert self.G is not None and self.E is not None, "G and E must not be None"
        prediction_loss = torch.sum((predictions - targets)**2)
        gene_penalty = self.gene_regularization * torch.sum(self.G ** 2)
        env_penalty = self.env_regularization * torch.sum(self.E ** 2)
        return prediction_loss + gene_penalty + env_penalty

    def fit(self, X_gene, X_env, y):
        """Fit the Bilinear model using Gradient Descent"""
        num_samples, num_gene_features = X_gene.shape
        _, num_env_features = X_env.shape
        torch.manual_seed(self.seed)
        # build model: fill G & E matrices with random Normal values
        self.G = nn.Parameter(torch.randn(self.num_traits, num_gene_features, device=self.device))
        self.E = nn.Parameter(torch.randn(self.num_traits, num_env_features, device=self.device))

        # standardize target
        target = np.log(y) if self.log_target else y.copy()
        self.target_mean = target.mean()
        target = target - self.target_mean
        
        self.gene_mean = X_gene.mean(axis=0)
        self.gene_std = X_gene.std(axis=0)
        self.gene_std[self.gene_std < 1e-8] = 1.0
        target = torch.tensor(target, dtype=torch.float32)
        X_gene = torch.tensor(X_gene, dtype=torch.float32)
        X_env = torch.tensor(X_env, dtype=torch.float32)
        X_gene = self._prep_gene_features(X_gene)
        X_env = self._prep_env_features(X_env)

        optimizer = torch.optim.Adam([self.G, self.E], lr=self.learning_rate)
        self.loss_history = []
        # gradient descent
        for epoch in range(self.max_epochs):
            projected_genes = self.G @ X_gene.T
            projected_env = self.E @ X_env.T
            predictions = (projected_genes * projected_env).sum(dim=1)
            loss = self._loss(predictions, target)
            optimizer.zero_grad()
            loss.backward()
            # TODO: add early stopping based on loss changes
            optimizer.step()
            print(f"Epoch {epoch} Loss: {loss.item()}")
            self.loss_history.append(loss.item())
        return self

    @torch.no_grad()
    def predict(self, gene_expression, env_features):
        """Predict growth rate for new observations."""
        self.eval()
        gene_features = self._prep_gene_features(gene_expression)
        env_features = self._prep_env_features(env_features)
        gene_tensor = torch.tensor(
            gene_features,
            dtype=torch.float32,
            device=self.device
        )
        env_tensor = torch.tensor(
            env_features,
            dtype=torch.float32,
            device=self.device
        )
        centered_predictions = self.forward(gene_tensor, env_tensor)
        predictions = centered_predictions.cpu().numpy() + self.target_mean
        if self.log_target:
            predictions = np.exp(predictions)
        return predictions

    def _prep_gene_features(self, gene_expression):
        """Standardize gene expression and add a constant feature for bias."""
        standardized_genes = (gene_expression - self.gene_mean) / self.gene_std
        scaled_genes = standardized_genes / np.sqrt(standardized_genes.shape[1])
        constant_feature = np.ones((len(scaled_genes), 1))
        return np.hstack([scaled_genes, constant_feature])

    def _prep_env_features(self, env_features):
        """Append a constant feature to environment features for bias."""
        constant_feature = np.ones((len(env_features), 1))
        return np.hstack([env_features, constant_feature])


def metrics(y, p):
    p = np.asarray(p, float)
    r = np.corrcoef(y, p)[0, 1]
    r2 = 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)
    pp = np.clip(p, 1e-3, None)
    ratio = np.maximum(pp, y) / np.minimum(pp, y)
    return dict(R2=round(r2, 3), r=round(r, 3), geo_ratio_err=round(float(np.exp(np.mean(np.log(ratio)))), 3),
                within_1_5x=round(float(np.mean(ratio <= 1.5)), 3))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="Path to Merged_Data_5.csv")
    ap.add_argument("--all-strains", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--traits", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=1000)
    args = ap.parse_args()

    d, X, Y, y = load(args.csv, mg1655_only=not args.all_strains)
    groups = d["Experiment"].astype(str).values
    tr, te = next(GroupShuffleSplit(
        n_splits=1, test_size=0.2, random_state=args.seed
    ).split(X, y, groups))
    model = BilinearGD(num_traits=args.traits, seed=args.seed,
                       max_epochs=args.epochs).fit(X[tr], Y[tr], y[tr])
    p = model.predict(X[te], Y[te])
    print(f"Strains: {'all' if args.all_strains else 'MG1655'}")
    print(f"Train: {len(tr)} samples / {len(np.unique(groups[tr]))} experiments")
    print(f"Test:  {len(te)} samples / {len(np.unique(groups[te]))} experiments")
    print("Metrics:", metrics(y[te], p))
    print("Final training loss:", round(model.loss_history[-1], 3))