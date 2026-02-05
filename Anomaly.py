import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

data = load_breast_cancer()
X = data.data
y = data.target

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_normal = X[y == 1]

def inject_anomalies(X, fraction=0.05, noise_scale=5.0):
    n_anom = int(len(X) * fraction)
    indices = np.random.choice(len(X), n_anom, replace=False)
    X_anom = X[indices] + noise_scale * np.random.randn(n_anom, X.shape[1])
    return X_anom

X_anom = inject_anomalies(X_normal)

X_train = np.vstack([X_normal, X_anom])
y_train = np.hstack([np.zeros(len(X_normal)), np.ones(len(X_anom))])

X_train, X_test, y_train, y_test = train_test_split(
    X_train, y_train, test_size=0.3, stratify=y_train, random_state=42
)

train_loader = DataLoader(
    TensorDataset(torch.tensor(X_train, dtype=torch.float32)),
    batch_size=64, shuffle=True
)

class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.mu = nn.Linear(32, latent_dim)
        self.logvar = nn.Linear(32, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = self.reparameterize(mu, logvar)
        x_hat = self.decoder(z)
        return x_hat, mu, logvar

def vae_loss(x, x_hat, mu, logvar, beta):
    recon_loss = nn.functional.mse_loss(x_hat, x, reduction='mean')
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl, recon_loss, kl

def beta_schedule(epoch, max_beta=1.0, warmup_epochs=30):
    return min(max_beta, epoch / warmup_epochs)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = VAE(input_dim=X.shape[1], latent_dim=8).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)

epochs = 100

for epoch in range(epochs):
    model.train()
    beta = beta_schedule(epoch)
    total_loss = 0
    for (x_batch,) in train_loader:
        x_batch = x_batch.to(device)
        optimizer.zero_grad()
        x_hat, mu, logvar = model(x_batch)
        loss, recon, kl = vae_loss(x_batch, x_hat, mu, logvar, beta)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    if epoch % 10 == 0:
        print(f"Epoch {epoch:03d} | Loss {total_loss:.4f} | β={beta:.3f}")

def anomaly_score(model, X, alpha=0.7):
    model.eval()
    X = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        x_hat, mu, logvar = model(X)
        recon = torch.mean((X - x_hat) ** 2, dim=1)
        kl = -0.5 * torch.sum(1 + logvar - mu**2 - logvar.exp(), dim=1)
    return (alpha * recon + (1 - alpha) * kl).cpu().numpy()

scores = anomaly_score(model, X_test)
auc = roc_auc_score(y_test, scores)
print("Final ROC-AUC:", auc)