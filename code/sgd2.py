import numpy as np
import matplotlib.pyplot as plt

# ----------------------------
# 1D linear regression data
# ----------------------------
def make_1d_data(n=2000, w_true=2.0, sigma_eps=0.5, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = w_true * x + sigma_eps * rng.normal(size=n)
    return x, y

# closed-form optimum for 1D least squares:
# minimize (1/2n) sum (w x_i - y_i)^2
def w_star_closed_form(x, y):
    return (x @ y) / (x @ x)

# 1D SGD
def run_sgd_1d(x, y, w0, eta=0.05, steps=20000, seed=0):
    rng = np.random.default_rng(seed)
    n = len(x)
    w = float(w0)
    traj = np.zeros(steps + 1)
    traj[0] = w
    for k in range(steps):
        i = rng.integers(0, n)
        grad_i = (w * x[i] - y[i]) * x[i]
        w = w - eta * grad_i
        traj[k+1] = w
    return traj

# estimate OU params for 1D quadratic case
def estimate_ou_params_1d(x, y, w_star, eta):
    """
    Near optimum, gradient of full loss is H (w - w_star), with
      H = (1/n) sum x_i^2
    SGD noise: g_i(w) - grad_full(w). At w_star, grad_full = 0.
      g_i(w_star) = (w_star x_i - y_i) x_i = -eps_i x_i
    so Var(g_i(w_star)) ~ Var(eps_i x_i).
    We match OU:
      d(w - w*) = -H (w - w*) dt + sigma dW_t
    A common small-step matching is sigma^2 ≈ eta * Var(g_i(w*))
    """
    H = np.mean(x**2)
    eps = y - w_star * x
    var_g = np.mean((eps * x)**2)  # since g_i(w*) = -(eps_i x_i)
    sigma2 = eta * var_g
    sigma = np.sqrt(sigma2)
    gamma = H
    mu = w_star
    return gamma, sigma, mu

# OU mean/var for centered OU: dZ = -gamma Z dt + sigma dW
# where Z_t = w_t - mu
def ou_mean_var(t, z0, gamma, sigma):
    m = z0 * np.exp(-gamma * t)
    v = (sigma**2 / (2*gamma)) * (1 - np.exp(-2*gamma*t))
    return m, v

# ----------------------------
# Make "Figure 7 style" plot
# ----------------------------
x, y = make_1d_data(n=5000, w_true=2.0, sigma_eps=0.5, seed=1)

eta = 0.05
steps = 20000
t_end = 8.0
# choose time grid by mapping iteration -> time: t_k = k * eta
# to end at t_end, we need K such that K*eta ≈ t_end
K = int(t_end / eta)
K = min(K, steps)

w_star = w_star_closed_form(x, y)
gamma, sigma, mu = estimate_ou_params_1d(x, y, w_star, eta)

# initial condition (pick something far from mu to see decay)
w0 = mu + 4.0

# run 3 SGD trajectories
seeds = [0, 1, 2]
trajs = [run_sgd_1d(x, y, w0=w0, eta=eta, steps=K, seed=s) for s in seeds]

# time axis
t = np.arange(K+1) * eta

# OU mean/95% band
z0 = w0 - mu
m_z, v_z = ou_mean_var(t, z0, gamma, sigma)
m_w = mu + m_z
std_w = np.sqrt(v_z)
upper = m_w + 1.96 * std_w
lower = m_w - 1.96 * std_w

# plot
plt.figure(figsize=(8,4))
for j, tr in enumerate(trajs):
    plt.plot(t, tr, linewidth=1, label=f"SGD sample {j+1}")
plt.plot(t, m_w, "k--", linewidth=2, label="OU mean (theory)")
plt.fill_between(t, lower, upper, color="gray", alpha=0.2, label="95% band (theory)")
plt.xlabel("time t  (t = k * eta)")
plt.ylabel("w_t")
plt.title(f"SGD trajectories vs OU mean/variance band (eta={eta})")
plt.legend()
plt.tight_layout()
plt.show()

print("w_star (closed form) =", w_star)
print("OU params: gamma =", gamma, ", sigma =", sigma, ", mu =", mu)
