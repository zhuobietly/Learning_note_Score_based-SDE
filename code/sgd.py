import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Config (change here)
# ============================================================
seed_data = 0
seed_sgd = 1

d = 1              # try: 1, 2, 5
n = 5000           # number of samples
sigma_eps = 0.3    # observation noise in y = X w* + eps

eta = 0.05         # SGD constant step size (try 0.01 / 0.05 / 0.1)
steps = 30000
burnin = 0     # post-burn-in region used for OU-like statistics

max_noise_samples = 20000  # for estimating gradient noise covariance
# ============================================================


# ============================================================
# Data generation: linear regression with noise
# ============================================================
def make_linear_regression(n, d, sigma_eps, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    w_star = np.full((d,),10)
    eps = sigma_eps * rng.normal(size=(n,))
    y = X @ w_star + eps
    return X, y, w_star

def full_loss_and_grad(X, y, w):
    n = X.shape[0]
    r = X @ w - y
    loss = 0.5 * np.mean(r**2)
    grad = (X.T @ r) / n
    return loss, grad

def sample_grad(x_i, y_i, w):
    r = x_i @ w - y_i
    return r * x_i

def estimate_hessian(X):
    n = X.shape[0]
    return (X.T @ X) / n

def estimate_grad_noise_cov(X, y, w_ref, max_samples=20000, seed=0):
    """
    Sigma_g = Cov(g_i(w_ref) - ∇F(w_ref)).
    This is the 'local' gradient noise covariance used in OU approximation.
    """
    rng = np.random.default_rng(seed)
    n, d = X.shape
    _, grad_full = full_loss_and_grad(X, y, w_ref)

    m = min(max_samples, n)
    idx = rng.integers(0, n, size=m)

    G = np.zeros((m, d))
    for t, i in enumerate(idx):
        gi = sample_grad(X[i], y[i], w_ref)
        G[t] = gi - grad_full

    Sigma_g = (G.T @ G) / m
    return Sigma_g

def solve_continuous_lyapunov(A, Q):
    """
    Solve A C + C A^T = Q (continuous-time Lyapunov) via vectorization.
    (I ⊗ A + A ⊗ I) vec(C) = vec(Q)
    """
    d = A.shape[0]
    I = np.eye(d)
    K = np.kron(I, A) + np.kron(A, I)
    vecQ = Q.reshape(-1)
    vecC = np.linalg.solve(K, vecQ)
    return vecC.reshape(d, d)

def ou_stationary_covariance(H, Sigma_g, eta):
    """
    A common matching for small eta:
      H C + C H = eta * Sigma_g
    (OU stationary covariance approximation)
    """
    Q = eta * Sigma_g
    C = solve_continuous_lyapunov(H, Q)
    return C


# ============================================================
# SGD
# ============================================================
def run_sgd(X, y, w0, eta, steps, seed=0, log_every=200):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    w = w0.copy()
    traj = np.zeros((steps + 1, d))
    traj[0] = w
    logs = []
    for k in range(steps):
        i = rng.integers(0, n)
        g = sample_grad(X[i], y[i], w)
        w = w - eta * g
        traj[k + 1] = w
        if (k + 1) % log_every == 0:
            L, _ = full_loss_and_grad(X, y, w)
            logs.append((k + 1, L))
    return traj, np.array(logs)


# ============================================================
# Plot functions
# ============================================================
def plot_1d_data_and_true_line(X, y, w_star):
    x = X[:, 0]
    plt.figure()
    plt.scatter(x, y, s=10, alpha=0.7, label="data (x,y)")
    xx = np.linspace(x.min(), x.max(), 200)
    plt.plot(xx, w_star[0] * xx, linewidth=2, label="true line y = w* x")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("1D data: linear regression with noise")
    plt.legend()
    plt.show()

def plot_1d_loss_landscape(X, y, w_star):
    ws = np.linspace(w_star[0] - 4, w_star[0] + 4, 500)
    Ls = np.array([full_loss_and_grad(X, y, np.array([w]))[0] for w in ws])
    plt.figure()
    plt.plot(ws, Ls, linewidth=2)
    plt.axvline(w_star[0], linestyle="--", label="w*")
    plt.xlabel("w")
    plt.ylabel("F(w)")
    plt.title("1D loss landscape (quadratic)")
    plt.legend()
    plt.show()

def plot_loss_curve(logs):
    plt.figure()
    plt.plot(logs[:, 0], logs[:, 1], linewidth=2)
    plt.xlabel("iteration")
    plt.ylabel("full loss F(w)")
    plt.title("SGD optimization curve")
    plt.show()

def plot_1d_sgd_path_on_loss(X, y, traj, w_star, stride=20):
    # Plot loss curve and overlay SGD path (subsampled)
    ws = np.linspace(w_star[0] - 4, w_star[0] + 4, 500)
    Ls = np.array([full_loss_and_grad(X, y, np.array([w]))[0] for w in ws])

    w_path = traj[::stride, 0]
    L_path = np.array([full_loss_and_grad(X, y, np.array([w]))[0] for w in w_path])

    plt.figure()
    plt.plot(ws, Ls, linewidth=2, label="loss F(w)")
    plt.plot(w_path, L_path, marker=".", linestyle="-", alpha=0.7, label="SGD path")
    plt.axvline(w_star[0], linestyle="--", label="w*")
    plt.xlabel("w")
    plt.ylabel("F(w)")
    plt.title("SGD path on 1D loss landscape")
    plt.legend()
    plt.show()

def plot_post_burnin_timeseries(traj, burnin, title_prefix=""):
    W = traj[burnin:]
    w_mean = W.mean(axis=0)

    plt.figure()
    # plot first coordinate time series (always exists)
    plt.plot(W[:, 0], linewidth=1)
    plt.axhline(w_mean[0], linestyle="--", label="post-burnin mean (coord 0)")
    plt.xlabel("post-burnin iteration")
    plt.ylabel("w[0]")
    plt.ylim(8,11)
    plt.title(f"{title_prefix}Post burn-in SGD trajectory (coord 0)")
    plt.legend()
    plt.show()

def plot_2d_contours_and_path(X, y, traj, w_star, grid_halfwidth=3.0, grid_points=120, stride=5):
    # Only valid for d=2
    assert X.shape[1] == 2
    w0 = w_star - grid_halfwidth
    w1 = w_star + grid_halfwidth
    w1s = np.linspace(w0[0], w1[0], grid_points)
    w2s = np.linspace(w0[1], w1[1], grid_points)
    W1, W2 = np.meshgrid(w1s, w2s)

    Z = np.zeros_like(W1)
    for i in range(grid_points):
        for j in range(grid_points):
            w = np.array([W1[i, j], W2[i, j]])
            Z[i, j] = full_loss_and_grad(X, y, w)[0]

    plt.figure()
    plt.contour(W1, W2, Z, levels=25)
    path = traj[::stride, :]
    plt.plot(path[:, 0], path[:, 1], marker=".", linestyle="-", alpha=0.7, label="SGD path")
    plt.plot([w_star[0]], [w_star[1]], marker="*", markersize=12, label="w*")
    plt.xlabel("w[0]")
    plt.ylabel("w[1]")
    plt.title("2D loss contours with SGD trajectory")
    plt.legend()
    plt.show()

def plot_cov_diag_emp_vs_ou(C_emp, C_ou):
    plt.figure()
    plt.plot(np.diag(C_emp), marker="o", linestyle="-", label="empirical var (SGD)")
    plt.plot(np.diag(C_ou), marker="x", linestyle="--", label="OU predicted var")
    plt.xlabel("coordinate")
    plt.ylabel("variance")
    plt.title("Post-burnin variance: SGD vs OU prediction")
    plt.legend()
    plt.show()

def plot_projection_ou_like(traj, burnin, H, title_prefix=""):
    """
    Project post-burnin fluctuations onto one Hessian eigenvector
    => should look mean-reverting and roughly Gaussian in steady state.
    """
    W = traj[burnin:]
    w_mean = W.mean(axis=0)

    # eigen-decomposition (H is symmetric psd)
    evals, evecs = np.linalg.eigh(H)
    # take a direction with largest curvature (last eigenvector)
    v = evecs[:, -1]
    z = (W - w_mean) @ v

    plt.figure()
    plt.plot(z[:3000], linewidth=1)
    plt.axhline(z.mean(), linestyle="--", label="mean")
    plt.xlabel("post-burnin iteration")
    plt.ylabel("projection z")
    plt.title(f"{title_prefix}Projected fluctuations (along top Hessian eigvec)")
    plt.legend()
    plt.show()

    plt.figure()
    plt.hist(z, bins=50, density=True)
    plt.xlabel("projection z")
    plt.ylabel("density")
    plt.title(f"{title_prefix}Histogram of projected steady-state fluctuations")
    plt.show()


# ============================================================
# Main
# ============================================================
def main():
    X, y, w_star = make_linear_regression(n=n, d=d, sigma_eps=sigma_eps, seed=seed_data)

    # run SGD
    w0 = w0 = np.full((d,), 1000.0)
    traj, logs = run_sgd(X, y, w0, eta=eta, steps=steps, seed=seed_sgd, log_every=1)

    # plots: always available
    print("loss curve:")
    plot_loss_curve(logs)
    print("post-burnin timeseries (coord 0):")
    plot_post_burnin_timeseries(traj, burnin, title_prefix=f"(d={d}, eta={eta}) ")

    # special plots depending on dimension
    if d == 1:
        plot_1d_data_and_true_line(X, y, w_star)
        plot_1d_loss_landscape(X, y, w_star)
        plot_1d_sgd_path_on_loss(X, y, traj, w_star, stride=10)

    if d == 2:
        plot_2d_contours_and_path(X, y, traj, w_star, grid_halfwidth=3.0, grid_points=120, stride=10)

    # OU diagnostics (works for any d)
    W = traj[burnin:]
    w_mean = W.mean(axis=0)
    C_emp = np.cov(W.T, bias=True)

    H = estimate_hessian(X)
    Sigma_g = estimate_grad_noise_cov(X, y, w_ref=w_mean, max_samples=max_noise_samples, seed=42)
    C_ou = ou_stationary_covariance(H, Sigma_g, eta)

    print("====================================================")
    print(f"d={d}, n={n}, eta={eta}, steps={steps}, burnin={burnin}")
    print("||w_mean - w_star|| =", np.linalg.norm(w_mean - w_star))
    print("trace(C_emp) =", np.trace(C_emp))
    print("trace(C_ou)  =", np.trace(C_ou))
    print("====================================================")

    plot_cov_diag_emp_vs_ou(C_emp, C_ou)
    plot_projection_ou_like(traj, burnin, H, title_prefix=f"(d={d}, eta={eta}) ")

if __name__ == "__main__":
    main()
