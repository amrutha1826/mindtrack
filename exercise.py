import numpy as np

# -------------------------
# Given parameters
# -------------------------

# Encoder parameters
mu_phi = 1.5
sigma_phi = 0.7

# Prior parameters
mu_p = 0.0
sigma_p = 1.0

# Decoder parameters
def f_theta(z):
    return 4 * z + 2

sigma_x2 = 0.25  # decoder noise variance

# Observed data
x_true = 12.8
z_sample = 1.8

# -------------------------
# 1. KL Divergence
# KL(q(z|x) || p(z)) for univariate Gaussians
# -------------------------

kl_div = (
    np.log(sigma_p / sigma_phi)
    + (sigma_phi**2 + (mu_phi - mu_p)**2) / (2 * sigma_p**2)
    - 0.5
)

# -------------------------
# 2. Reconstruction Loss (MSE)
# -------------------------

x_recon = f_theta(z_sample)
reconstruction_loss = (x_true - x_recon) ** 2

# -------------------------
# 3. Total VAE Loss
# -------------------------

total_loss = reconstruction_loss + kl_div

# -------------------------
# 4. Generate New Synthetic Spending
# -------------------------

z_new = 1.2
epsilon = 0.1  # sampled noise from N(0, 0.25)

x_new = f_theta(z_new) + epsilon

# -------------------------
# Print Results
# -------------------------

print("KL Divergence:", kl_div)
print("Reconstructed x:", x_recon)
print("Reconstruction Loss:", reconstruction_loss)
print("Total VAE Loss:", total_loss)
print("New Synthetic Spending:", x_new)