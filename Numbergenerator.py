import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy.stats import truncnorm, weibull_min, uniform

# === SETTINGS ===
N_SAMPLES = 500
output_dir = r"C:\Users\guusv\OneDrive\Documenten\SET 2\Thesis\All files"

# Parameter ranges
H_range = (2.0, 10.0)           # synchronous-machine inertia (s)
P_rated = 1.0                   # rated load in pu
load_sigma = 0.05               # 5% standard deviation
load_min = P_rated * 0.85       # -15% limit
load_max = P_rated * 1.15       # +15% limit

# Weibull parameters
k_weibull = 2.1
lambda_weibull = 11.0
wind_min = 8.0
wind_max = 18.0

# === LHS sampler ===
def lhs_numpy(n_samples, n_variables, seed=None):
    """Simple Latin-Hypercube sampler in [0,1]."""
    if seed is not None:
        np.random.seed(seed)
    cut = np.linspace(0, 1, n_samples + 1)
    u = np.random.rand(n_samples, n_variables)
    rdpoints = np.zeros_like(u)
    for j in range(n_variables):
        a, b = cut[:-1], cut[1:]
        rdpoints[:, j] = u[:, j] * (b - a) + a
        np.random.shuffle(rdpoints[:, j])
    return rdpoints

lhs = lhs_numpy(N_SAMPLES, 4, seed=42)

# === Map LHS samples to distributions ===

# H: uniform
H = uniform.ppf(lhs[:,0], loc=H_range[0], scale=H_range[1]-H_range[0])

# Load: truncated Gaussian
a, b = (load_min - P_rated)/load_sigma, (load_max - P_rated)/load_sigma
Initial_Load_pu = truncnorm.ppf(lhs[:,1], a, b, loc=P_rated, scale=load_sigma)

# Wind speed: truncated Weibull (we use inverse CDF)
# Compute CDF of Weibull at min and max
cdf_min = weibull_min.cdf(wind_min, c=k_weibull, scale=lambda_weibull)
cdf_max = weibull_min.cdf(wind_max, c=k_weibull, scale=lambda_weibull)
WindSpeed_WPP1 = weibull_min.ppf(cdf_min + lhs[:,2]*(cdf_max - cdf_min), c=k_weibull, scale=lambda_weibull)
WindSpeed_WPP2 = weibull_min.ppf(cdf_min + lhs[:,3]*(cdf_max - cdf_min), c=k_weibull, scale=lambda_weibull)

# Round to 3 decimals
H = np.round(H, 3)
Initial_Load_pu = np.round(Initial_Load_pu, 3)
WindSpeed_WPP1 = np.round(WindSpeed_WPP1, 3)
WindSpeed_WPP2 = np.round(WindSpeed_WPP2, 3)

# === Write output ===
os.makedirs(output_dir, exist_ok=True)
def write_txt(name, arr):
    path = os.path.join(output_dir, name)
    np.savetxt(path, arr, fmt="%.6f", comments="")
    print(f"Saved {path}")

write_txt("H_values.txt", H)
write_txt("Initial_Load_pu.txt", Initial_Load_pu)
write_txt("WindSpeed_WPP1.txt", WindSpeed_WPP1)
write_txt("WindSpeed_WPP2.txt", WindSpeed_WPP2)

print("\nAll parameter files generated successfully.")


fig, ax = plt.subplots(figsize=(6,5))

# === Load histogram ===
counts, bins, _ = ax.hist(
    Initial_Load_pu, bins=30, density=False, alpha=0.7, color='lightgreen', edgecolor='black'
)

# Compute bin width
bin_width = bins[1] - bins[0]

# Overlay scaled PDF
x_load = np.linspace(load_min, load_max, 1000)
pdf_load = (1/(load_sigma*np.sqrt(2*np.pi))) * np.exp(-0.5*((x_load-P_rated)/load_sigma)**2)
pdf_load_scaled = pdf_load * N_SAMPLES * bin_width  
ax.plot(x_load, pdf_load_scaled, 'r', linewidth=2, label='Gaussian PDF (untruncated)')

# Formatting
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=N_SAMPLES))
ax.set_title('Distribution of Initial Load (pu)')
ax.set_xlabel('Load (pu)')
ax.set_ylabel('Percentage of Samples per Bin (%)')
ax.legend()
ax.grid(True)

plt.tight_layout()
plt.show()

# === Wind speed histograms for WPP1 and WPP2 ===

fig, axs = plt.subplots(1, 2, figsize=(12, 5))  # adjust number if subplot[0] is used for something else

# Common truncated Weibull PDF setup
x_wind = np.linspace(wind_min, wind_max, 1000)
pdf_wind_full = weibull_min.pdf(x_wind, c=k_weibull, scale=lambda_weibull)
cdf_min = weibull_min.cdf(wind_min, c=k_weibull, scale=lambda_weibull)
cdf_max = weibull_min.cdf(wind_max, c=k_weibull, scale=lambda_weibull)
trunc_norm_factor = cdf_max - cdf_min
pdf_wind_trunc = pdf_wind_full / trunc_norm_factor

# === Subplot 2: WPP1 Wind Speed ===
counts1, bins1, _ = axs[0].hist(
    WindSpeed_WPP1, bins=30, density=False, alpha=0.7, color='skyblue', edgecolor='black'
)
bin_width1 = bins1[1] - bins1[0]
pdf_wind_scaled1 = pdf_wind_trunc * N_SAMPLES * bin_width1
axs[0].plot(x_wind, pdf_wind_scaled1, 'r', linewidth=2, label='Truncated Weibull PDF')

axs[0].yaxis.set_major_formatter(mtick.PercentFormatter(xmax=N_SAMPLES))
axs[0].set_title('Distribution of Wind Speed – WPP1')
axs[0].set_xlabel('Wind Speed (m/s)')
axs[0].set_ylabel('Percentage of Samples per Bin (%)')
axs[0].legend()
axs[0].grid(True)

# === Subplot 3: WPP2 Wind Speed ===
counts2, bins2, _ = axs[1].hist(
    WindSpeed_WPP2, bins=30, density=False, alpha=0.7, color='salmon', edgecolor='black'
)
bin_width2 = bins2[1] - bins2[0]
pdf_wind_scaled2 = pdf_wind_trunc * N_SAMPLES * bin_width2
axs[1].plot(x_wind, pdf_wind_scaled2, 'r', linewidth=2, label='Truncated Weibull PDF')

axs[1].yaxis.set_major_formatter(mtick.PercentFormatter(xmax=N_SAMPLES))
axs[1].set_title('Distribution of Wind Speed – WPP2')
axs[1].set_xlabel('Wind Speed (m/s)')
axs[1].set_ylabel('Percentage of Samples per Bin (%)')
axs[1].legend()
axs[1].grid(True)

plt.tight_layout()
plt.show()