import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from scipy.signal import savgol_filter
from numpy.polynomial import Polynomial

##########################################
############## Parameters ################
##########################################
data_folder = r"C:\Users\guusv\OneDrive\Documenten\SET 2\Thesis\Files\RSCAD_simulated_csvs"
freq_nominal = 50.0                  # [Hz]
total_time = 5.0                     # [s]
analysis_window = 2.0                # [s]  # extend to include next-period estimation window
segment_length = 0.5                 # [s]
load_step_time = 0.5                 # [s]
wl_freq = 101                        # savgol_window_length Frequency curves (must be odd)
wl_rocof = 201                       # savgol_window_length RocoF curves (must be odd)
wl_sg = 51                          # savgol_window_length sg curves (must be odd)
wl_mmc = 51                         # savgol_window_length mmc curves (must be odd)
savgol_polyorder = 3                 # polynomial degree for Savgol filters
poly_order_freq = 3                  # polynomial degree for freq measurements (N+1)
poly_order_rocof = 4                 # polynomial degree for RoCoF measurements
poly_order_sg = 3                    # polynomial degree for sg gen
poly_order_mmc = 3                  # polynomial degree for  mmc gen
Data_set_making = True               # to turn dataset making on/off

##########################################
############## Helpers ###################
##########################################

def safe_savgol_derivative(y, t, window_length_preference=101, polyorder=3):
    n = len(y)
    if n < 3:
        return np.full_like(y, np.nan)
    # compute sampling spacing (handle non-uniform by using average dt)
    dt = np.mean(np.diff(t))
    # make window odd and <= n
    wl = min(window_length_preference, n if n % 2 == 1 else n-1)

    try:
        deriv = savgol_filter(y, window_length=wl, polyorder=polyorder, deriv=1, delta=dt, mode='interp')
        return deriv
    except Exception:
        pass

def extract_case_params(filename):
    inertia_match = re.search(r"H1[_]?(\d+)", filename)
    pint_match = re.search(r"Pint[_]?(\d+)", filename)
    w1_match = re.search(r"W1[_]?(\d+)", filename)
    w2_match = re.search(r"W2[_]?(\d+)", filename)
    inertia = float(inertia_match.group(1)) / 1000.0 if inertia_match else np.nan
    pint = float(pint_match.group(1)) / 1000.0 if pint_match else np.nan
    wpp1 = float(w1_match.group(1)) if w1_match else np.nan
    wpp2 = float(w2_match.group(1)) if w2_match else np.nan
    return inertia, pint, wpp1, wpp2

def poly_coeffs_power_basis(poly_fit_obj, deg):
    """
    Convert Polynomial.fit(...) object to standard power basis coefficients
    in increasing order: [c0, c1, c2, ...] length = deg+1
    """
    p_conv = poly_fit_obj.convert()  # convert to standard basis on original domain
    coeffs = np.asarray(p_conv.coef).copy()
    if len(coeffs) < deg + 1:
        coeffs = np.pad(coeffs, (0, deg + 1 - len(coeffs)), 'constant')
    elif len(coeffs) > deg + 1:
        coeffs = coeffs[:deg+1]
    return coeffs

##########################################
######## Load and process files ##########
##########################################

all_data = []

for file in sorted(os.listdir(data_folder)):
    if not file.lower().endswith('.csv'):
        continue
    file_path = os.path.join(data_folder, file)
    try:
        df = pd.read_csv(file_path)
    except Exception:
        continue

    if df.shape[1] < 2:
        continue

    time = df.iloc[:, 0].values.astype(float)
    signal = df.iloc[:, 1].values.astype(float)

    # trim
    mask_total = time <= total_time
    time = time[mask_total]
    signal = signal[mask_total]
    if len(time) < 3:
        continue

    inertia, pint, wpp1, wpp2 = extract_case_params(file)
    avg_dt = np.mean(np.diff(time))

    # classify
    if "Freq_Load" in file:
        try:
            freq = savgol_filter(signal, window_length=wl_freq, polyorder=savgol_polyorder, deriv=0, delta=avg_dt, mode='interp')
        except Exception:
            freq = signal.copy()

        freq_dev = freq - freq_nominal

        # derivative strictly AFTER the load step (exclude pre-step region)
        post_mask = time >= load_step_time
        time_post = time[post_mask]
        freq_post = freq[post_mask]
        freq_derivative_post = safe_savgol_derivative(freq_post, time_post, window_length_preference=wl_rocof, polyorder=savgol_polyorder)
        
        # Build full-length array with no pre-step values
        freq_derivative = np.full_like(freq, np.nan)
        freq_derivative[post_mask] = freq_derivative_post

        all_data.append({
            'filename': file,
            'type': 'frequency',
            'inertia': inertia,
            'pint': pint,
            'wpp1': wpp1,
            'wpp2': wpp2,
            'signal': freq,
            'derivative': freq_derivative,
            'time': time,

        })

    elif "Output_power_SG1" in file:
        try:
            sg_smooth = savgol_filter(signal, window_length=wl_sg, polyorder=savgol_polyorder, mode='interp')
        except Exception:
            sg_smooth = signal.copy()

        all_data.append({
            'filename': file,
            'type': 'sg_power',
            'inertia': inertia,
            'pint': pint,
            'wpp1': wpp1,
            'wpp2': wpp2,
            'signal': sg_smooth,             # uses smoothed data
            'avg_pre_step': avg_pre_step_sg,
            'time': time,
        })

    elif "OutputP_CSA1" in file or "Output_power_CSA1" in file:
        # Apply Savitzky–Golay smoothing to MMC power
        try:
            mmc_smooth = savgol_filter(signal, window_length=wl_mmc, polyorder=savgol_polyorder, mode='interp')
        except Exception:
            mmc_smooth = signal.copy()


        time_rel = time - load_step_time
        all_data.append({
            'filename': file,
            'type': 'mmc_power',
            'inertia': inertia,
            'pint': pint,
            'wpp1': wpp1,
            'wpp2': wpp2,
            'signal': mmc_smooth,           # <-- use smoothed data
            'time': time,
        })

# group by (inertia, pint)
cases = {}
for d in all_data:
    key = (d['inertia'], d['pint'])
    if key not in cases:
        cases[key] = {}
    cases[key][d['type']] = d

        
##################################################
########### Polynomial feature extraction ########
##################################################

nn_data = []
case_counter = 1

# Fixed frequency segments relative to the disturbance: [0.5-1.0], [1.0-1.5], [1.5-2.0] s
fixed_freq_segments = [(0.5, 1.0), (1.0, 1.5), (1.5, 2.0)]

for (inertia, pint), signals in cases.items():
    if 'frequency' not in signals:
        continue

    freq_info = signals['frequency']
    t = freq_info['time']
    f = freq_info['signal']
    rocof = freq_info['derivative']

    # post-disturbance absolute window and relative arrays
    mask = (t >= load_step_time) & (t <= load_step_time + analysis_window)
    t_post = t[mask] - load_step_time  # relative 0..analysis_window
    f_post = f[mask]
    rocof_post = rocof[mask]

    if len(t_post) < max(poly_order_freq, poly_order_rocof) + 1:
        continue

    # Access SG/MMC signals (absolute time axes)
    has_sg = 'sg_power' in signals
    has_mmc = 'mmc_power' in signals
    t_sg = signals['sg_power']['time'] if has_sg else None
    P_sg = signals['sg_power']['signal'] if has_sg else None
    t_mmc = signals['mmc_power']['time'] if has_mmc else None
    P_mmc = signals['mmc_power']['signal'] if has_mmc else None

    # Build exactly three segments per case
    for (seg_start_rel, seg_end_rel) in fixed_freq_segments:
        # Fit frequency and RoCoF polynomials on the requested relative segment
        mask_seg = (t_post >= seg_start_rel) & (t_post < seg_end_rel)
        if np.sum(mask_seg) < poly_order_freq + 1:
            continue

        t_seg = t_post[mask_seg]
        f_seg = f_post[mask_seg]
        r_seg = rocof_post[mask_seg]

        # Normalize time to [0, 1]
        if t_seg[-1] > t_seg[0]:
            t_norm = (t_seg - t_seg[0]) / (t_seg[-1] - t_seg[0])
        else:
            t_norm = np.linspace(0, 1, len(t_seg))

        # Polynomial fits for frequency and RoCoF
        poly_f = Polynomial.fit(t_norm, f_seg, deg=poly_order_freq)
        coeffs_f = poly_coeffs_power_basis(poly_f, poly_order_freq)

        poly_r = Polynomial.fit(t_norm, r_seg, deg=poly_order_rocof)
        coeffs_r = poly_coeffs_power_basis(poly_r, poly_order_rocof)

        # Absolute times for the frequency segment
        start_abs = load_step_time + seg_start_rel
        end_abs = load_step_time + seg_end_rel

        # Targets: next-period power windows shifted by +0.5 s
        sg_coeffs_ok = False
        mmc_coeffs_ok = False
        coeffs_sg = None
        coeffs_mmc = None

        if has_sg:
            sg_start_abs = start_abs + segment_length
            sg_end_abs = end_abs + segment_length
            mask_sg = (t_sg >= sg_start_abs) & (t_sg < sg_end_abs)
            if np.sum(mask_sg) >= poly_order_sg + 1:
                t_sg_seg = t_sg[mask_sg]
                P_sg_seg = P_sg[mask_sg]
                t_norm_sg = (t_sg_seg - t_sg_seg[0]) / (t_sg_seg[-1] - t_sg_seg[0])
                poly_sg = Polynomial.fit(t_norm_sg, P_sg_seg, deg=poly_order_sg)
                coeffs_sg = poly_coeffs_power_basis(poly_sg, poly_order_sg)
                sg_coeffs_ok = True

        if has_mmc:
            mmc_start_abs = start_abs + segment_length
            mmc_end_abs = end_abs + segment_length
            mask_mmc = (t_mmc >= mmc_start_abs) & (t_mmc < mmc_end_abs)
            if np.sum(mask_mmc) >= poly_order_mmc + 1:
                t_mmc_seg = t_mmc[mask_mmc]
                P_mmc_seg = P_mmc[mask_mmc]
                t_norm_mmc = (t_mmc_seg - t_mmc_seg[0]) / (t_mmc_seg[-1] - t_mmc_seg[0])
                poly_mmc = Polynomial.fit(t_norm_mmc, P_mmc_seg, deg=poly_order_mmc)
                coeffs_mmc = poly_coeffs_power_basis(poly_mmc, poly_order_mmc)
                mmc_coeffs_ok = True

        # Require both SG and MMC targets to be present for a complete sample
        if not (sg_coeffs_ok and mmc_coeffs_ok):
            continue

        # Store sample (keep pint included)
        sample = {
            'case_number': case_counter,
            'inertia': inertia,
            'pint': pint,
            'wpp1': wpp1,
            'wpp2': wpp2,
            't_start_abs': float(start_abs),
            't_end_abs': float(end_abs)
        }

        for i, c in enumerate(coeffs_f):
            sample[f'f_coeff_{i}'] = c
        for i, c in enumerate(coeffs_r):
            sample[f'r_coeff_{i}'] = c
        for i, c in enumerate(coeffs_sg):
            sample[f'sg_coeff_{i}'] = c
        for i, c in enumerate(coeffs_mmc):
            sample[f'mmc_coeff_{i}'] = c

        nn_data.append(sample)
        case_counter += 1

# Save combined dataset and perform pint-based split (70/15/15)
if Data_set_making == True:
    nn_df = pd.DataFrame(nn_data)
    graph_folder = r"C:\Users\guusv\OneDrive\Documenten\SET 2\Thesis\Results\Graphs_new"
    os.makedirs(graph_folder, exist_ok=True)
    # p_int-based split: sort ascending and take 70/15/15
    if 'pint' not in nn_df.columns:
        raise ValueError("Column 'pint' not found in dataset; required for p_int-based split.")
    sorted_df = nn_df.sort_values(by='pint', ascending=True).reset_index(drop=True)
    N = len(sorted_df)
    n_train = int(round(0.70 * N))
    n_valid = int(round(0.15 * N))
    n_test = N - n_train - n_valid
    train_df = sorted_df.iloc[:n_train]
    valid_df = sorted_df.iloc[n_train:n_train + n_valid]
    test_df = sorted_df.iloc[n_train + n_valid:]
    train_path = os.path.join(r"C:\Users\guusv\OneDrive\Documenten\SET 2\Thesis\Files\nn_training_dataset_3_train_next.csv")
    valid_path = os.path.join(r"C:\Users\guusv\OneDrive\Documenten\SET 2\Thesis\Files\nn_training_dataset_3_valid_next.csv")
    test_path = os.path.join(r"C:\Users\guusv\OneDrive\Documenten\SET 2\Thesis\Files\nn_training_dataset_3_test_next.csv")
    train_df.to_csv(train_path, index=False)
    valid_df.to_csv(valid_path, index=False)
    test_df.to_csv(test_path, index=False)

    # Visualization of p_int split
    fig, ax = plt.subplots(figsize=(7,5))

    pint_values = sorted_df['pint'].values.astype(np.float64)
    load_min = float(np.min(pint_values))
    load_max = float(np.max(pint_values))
    bins = 30
    # Consistent bin edges across splits
    bin_edges = np.linspace(load_min, load_max, bins + 1)

    counts_all, _, _ = ax.hist(
        sorted_df['pint'].values,
        bins=30,
        stacked=True,
        alpha=0.8,
        edgecolor='black',
        color='lightgreen',
    )

    bin_width = bin_edges[1] - bin_edges[0]
    N_SAMPLES = len(pint_values)

    # Overlay scaled PDF
    x_load = np.linspace(load_min, load_max, 1000)
    P_rated = 1.0
    load_sigma = float(np.std(pint_values))
    if load_sigma > 0:
        pdf_load = (1/(load_sigma*np.sqrt(2*np.pi))) * np.exp(-0.5*((x_load-P_rated)/load_sigma)**2)
        pdf_load_scaled = pdf_load * N_SAMPLES * bin_width
        ax.plot(x_load, pdf_load_scaled, 'r', linewidth=2, label='Distr. function')

    # Formatting
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=N_SAMPLES))
    # ax.set_title('Distribution of Initial Load (pu)')
    ax.set_xlabel('Load (pu)')
    ax.set_ylabel('Percentage of Samples per Bin (%)')
    ax.legend(loc='upper right')
    ax.grid(True)
    ax.margins(x=0)

    plt.tight_layout()
    plt.show()

    # Visualization of p_int split
    try:
        fig, ax = plt.subplots(figsize=(7,5))

        pint_values = sorted_df['pint'].values.astype(np.float64)
        load_min = float(np.min(pint_values))
        load_max = float(np.max(pint_values))
        bins = 30
        # Consistent bin edges across splits
        bin_edges = np.linspace(load_min, load_max, bins + 1)

        # Stacked histogram: Train + Valid + Test in same bins
        counts_all, _, _ = ax.hist(
            [train_df['pint'].values, valid_df['pint'].values, test_df['pint'].values],
            bins=30,
            stacked=True,
            alpha=0.8,
            color=['lightgreen', 'lightyellow', 'lightblue'],
            edgecolor='black',
            label=['Training', 'Validation', 'Testing']
        )

        bin_width = bin_edges[1] - bin_edges[0]
        N_SAMPLES = len(pint_values)

        # Overlay scaled PDF
        x_load = np.linspace(load_min, load_max, 1000)
        P_rated = 1.0
        load_sigma = float(np.std(pint_values))
        if load_sigma > 0:
            pdf_load = (1/(load_sigma*np.sqrt(2*np.pi))) * np.exp(-0.5*((x_load-P_rated)/load_sigma)**2)
            pdf_load_scaled = pdf_load * N_SAMPLES * bin_width
            ax.plot(x_load, pdf_load_scaled, 'r', linewidth=2, label='Distr. function')

        # Formatting
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=N_SAMPLES))
        # ax.set_title('Distribution of Initial Load (pu)')
        ax.set_xlabel('Load (pu)')
        ax.set_ylabel('Percentage of Samples per Bin (%)')
        ax.legend(loc='upper left')
        ax.grid(True)
        ax.margins(x=0)

        plt.tight_layout()
        plt.show()
    except Exception as e:
        print(f"Split visualization skipped due to error: {e}")

print(f"Total cases: {len(nn_df)}")
print(f"Input columns: [Pint, {[c for c in nn_df.columns if 'coeff' in c]}]")
print(f"Run finished")