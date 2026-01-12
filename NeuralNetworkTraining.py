import tensorflow as tf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras import regularizers 

# Load dataset
train_csv = r"C:\Users\guusv\OneDrive\Documenten\SET 2\Thesis\Files\nn_training_dataset_3_train_next.csv"
valid_csv = r"C:\Users\guusv\OneDrive\Documenten\SET 2\Thesis\Files\nn_training_dataset_3_valid_next.csv"
test_csv  = r"C:\Users\guusv\OneDrive\Documenten\SET 2\Thesis\Files\nn_training_dataset_3_test_next.csv"

df_train = pd.read_csv(train_csv)
df_valid = pd.read_csv(valid_csv)
df_test  = pd.read_csv(test_csv)
df = pd.read_csv(train_csv)

# Define input variables
case_numbers = df['case_number'].values
X_Pint = df['pint'].values.reshape(-1, 1)
f_coeff_cols = [c for c in df.columns if c.startswith('f_coeff')]
r_coeff_cols = [c for c in df.columns if c.startswith('r_coeff')]
X_Freq = df[f_coeff_cols].values
X_Rocof = df[r_coeff_cols].values

# Define output variables
sg_coeff_cols = [c for c in df.columns if c.startswith('sg_coeff')]
mmc_coeff_cols = [c for c in df.columns if c.startswith('mmc_coeff')]
y = df[sg_coeff_cols + mmc_coeff_cols].values

# Store length for dynamic loss construction
n_mmc = len(mmc_coeff_cols)
n_sg = len(sg_coeff_cols)

# Compute per-coefficient variance (original scale) on whole dataset
coef_variances = np.var(y, axis=0) + 1e-12  # avoid divide zero
inv_var_weights = 1.0 / coef_variances
inv_var_weights /= np.sum(inv_var_weights) / len(inv_var_weights)  # normalize so average weight ~1

# Renormalize to keep overall scale comparable
inv_var_weights /= np.mean(inv_var_weights)
coef_weights_tf = tf.constant(inv_var_weights.astype(np.float32))

# Time points retained only for plotting/reconstruction (not used in loss)
curve_t_points = np.linspace(0.0, 1.0, 50).astype(np.float32)

# Split datasets into inputs/outputs
def split_cols(df_in):
    X_P = df_in['pint'].values.reshape(-1, 1)
    X_F = df_in[[c for c in df_in.columns if c.startswith('f_coeff')]].values
    X_R = df_in[[c for c in df_in.columns if c.startswith('r_coeff')]].values
    y_out = df_in[sg_coeff_cols + mmc_coeff_cols].values
    return X_R, X_F, X_P, y_out

X_train_R, X_train_F, X_train_P, y_train_unscaled = split_cols(df_train)
X_valid_R, X_valid_F, X_valid_P, y_valid_unscaled = split_cols(df_valid)
X_test_R,  X_test_F,  X_test_P,  y_test_unscaled  = split_cols(df_test)

# Fit scaler on training targets, then transform val/test
y_scaler = StandardScaler()
y_train = y_scaler.fit_transform(y_train_unscaled)
y_valid = y_scaler.transform(y_valid_unscaled)
y_test  = y_scaler.transform(y_test_unscaled)
y_mean = tf.constant(y_scaler.mean_.astype(np.float32))
y_std = tf.constant(y_scaler.scale_.astype(np.float32))

###############################
# Revised multi-branch network #
###############################

norm_Rocof = tf.keras.layers.Normalization()
norm_Freq = tf.keras.layers.Normalization()
norm_Pint = tf.keras.layers.Normalization()
norm_Rocof.adapt(X_train_R)
norm_Freq.adapt(X_train_F)
norm_Pint.adapt(X_train_P)

input_Rocof = tf.keras.layers.Input(shape=(X_Rocof.shape[1],), name="rocof_input")
input_Freq = tf.keras.layers.Input(shape=(X_Freq.shape[1],), name="freq_input")
input_Pint = tf.keras.layers.Input(shape=(1,), name="pint_input")

x_R = norm_Rocof(input_Rocof)
x_F = norm_Freq(input_Freq)
x_P = norm_Pint(input_Pint)

reg = regularizers.l2(1e-4)

# Rocof branch
rb = tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=reg)(x_R)
rb = tf.keras.layers.Dense(32, activation='relu', kernel_regularizer=reg)(rb)

# Frequency branch
fb = tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=reg)(x_F)
fb = tf.keras.layers.Dense(32, activation='relu', kernel_regularizer=reg)(fb)

# Pint branch (scalar)
pb = tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=reg)(x_P)
merged = tf.keras.layers.Concatenate()([rb, fb, pb])
merged = tf.keras.layers.Dense(32, activation='relu', kernel_regularizer=reg)(merged)

# Separate heads for SG and MMC for potential future differential tuning
sg_head = tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=reg)(merged)
sg_out = tf.keras.layers.Dense(len(sg_coeff_cols), name="sg_output")(sg_head)
mmc_head = tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=reg)(merged)
mmc_out = tf.keras.layers.Dense(len(mmc_coeff_cols), name="mmc_output")(mmc_head)
output = tf.keras.layers.Concatenate(name="concat_output")([sg_out, mmc_out])

model = tf.keras.Model(inputs=[input_Rocof, input_Freq, input_Pint], outputs=output, name="poly_coeff_model")

#########################
# Weighted loss function #
#########################

def composite_loss(y_true_scaled, y_pred_scaled):
    """Pure coefficient loss: weighted MSE on original-scale polynomial coefficients.
    First n_sg coefficients = SG, next n_mmc = MMC.
    Curve reconstruction terms removed per user request.
    """
    y_true_unscaled = y_true_scaled * y_std + y_mean
    y_pred_unscaled = y_pred_scaled * y_std + y_mean
    diff = y_pred_unscaled - y_true_unscaled
    coeff_mse_weighted = tf.reduce_sum(coef_weights_tf * tf.square(diff), axis=1) / tf.reduce_sum(coef_weights_tf)
    return tf.reduce_mean(coeff_mse_weighted)

#########################
# Metrics: Coeff RMSE/MAE and Curve RMSE/MAE
#########################

# Build fixed Vandermonde matrices over normalized time [0,1] for SG/MMC
curve_t_points_tf = tf.constant(curve_t_points, dtype=tf.float32)
powers_sg = tf.stack([tf.pow(curve_t_points_tf, i) for i in range(n_sg)], axis=1)  # (50, n_sg)
powers_mmc = tf.stack([tf.pow(curve_t_points_tf, i) for i in range(n_mmc)], axis=1)  # (50, n_mmc)

def coeff_rmse(y_true_scaled, y_pred_scaled):
    y_true_unscaled = y_true_scaled * y_std + y_mean
    y_pred_unscaled = y_pred_scaled * y_std + y_mean
    diff = y_pred_unscaled - y_true_unscaled
    rmse_per_sample = tf.sqrt(tf.reduce_mean(tf.square(diff), axis=1))
    return tf.reduce_mean(rmse_per_sample)

def coeff_mae(y_true_scaled, y_pred_scaled):
    y_true_unscaled = y_true_scaled * y_std + y_mean
    y_pred_unscaled = y_pred_scaled * y_std + y_mean
    diff = y_pred_unscaled - y_true_unscaled
    mae_per_sample = tf.reduce_mean(tf.abs(diff), axis=1)
    return tf.reduce_mean(mae_per_sample)

def _split_and_curves(y_true_unscaled, y_pred_unscaled):
    y_true_sg = y_true_unscaled[:, :n_sg]
    y_true_mmc = y_true_unscaled[:, n_sg:]
    y_pred_sg = y_pred_unscaled[:, :n_sg]
    y_pred_mmc = y_pred_unscaled[:, n_sg:]
    sg_true_curve = tf.matmul(y_true_sg, tf.transpose(powers_sg))
    sg_pred_curve = tf.matmul(y_pred_sg, tf.transpose(powers_sg))
    mmc_true_curve = tf.matmul(y_true_mmc, tf.transpose(powers_mmc))
    mmc_pred_curve = tf.matmul(y_pred_mmc, tf.transpose(powers_mmc))
    return sg_true_curve, sg_pred_curve, mmc_true_curve, mmc_pred_curve

def curve_rmse_combined(y_true_scaled, y_pred_scaled):
    y_true_unscaled = y_true_scaled * y_std + y_mean
    y_pred_unscaled = y_pred_scaled * y_std + y_mean
    sg_true_curve, sg_pred_curve, mmc_true_curve, mmc_pred_curve = _split_and_curves(y_true_unscaled, y_pred_unscaled)
    sg_rmse_per_sample = tf.sqrt(tf.reduce_mean(tf.square(sg_pred_curve - sg_true_curve), axis=1))
    mmc_rmse_per_sample = tf.sqrt(tf.reduce_mean(tf.square(mmc_pred_curve - mmc_true_curve), axis=1))
    combined_rmse = 0.5 * (sg_rmse_per_sample + mmc_rmse_per_sample)
    return tf.reduce_mean(combined_rmse)

def sg_curve_rmse(y_true_scaled, y_pred_scaled):
    y_true_unscaled = y_true_scaled * y_std + y_mean
    y_pred_unscaled = y_pred_scaled * y_std + y_mean
    sg_true_curve, sg_pred_curve, _, _ = _split_and_curves(y_true_unscaled, y_pred_unscaled)
    sg_rmse_per_sample = tf.sqrt(tf.reduce_mean(tf.square(sg_pred_curve - sg_true_curve), axis=1))
    return tf.reduce_mean(sg_rmse_per_sample)

def mmc_curve_rmse(y_true_scaled, y_pred_scaled):
    y_true_unscaled = y_true_scaled * y_std + y_mean
    y_pred_unscaled = y_pred_scaled * y_std + y_mean
    _, _, mmc_true_curve, mmc_pred_curve = _split_and_curves(y_true_unscaled, y_pred_unscaled)
    mmc_rmse_per_sample = tf.sqrt(tf.reduce_mean(tf.square(mmc_pred_curve - mmc_true_curve), axis=1))
    return tf.reduce_mean(mmc_rmse_per_sample)

def curve_mae_combined(y_true_scaled, y_pred_scaled):
    y_true_unscaled = y_true_scaled * y_std + y_mean
    y_pred_unscaled = y_pred_scaled * y_std + y_mean
    sg_true_curve, sg_pred_curve, mmc_true_curve, mmc_pred_curve = _split_and_curves(y_true_unscaled, y_pred_unscaled)
    sg_mae_per_sample = tf.reduce_mean(tf.abs(sg_pred_curve - sg_true_curve), axis=1)
    mmc_mae_per_sample = tf.reduce_mean(tf.abs(mmc_pred_curve - mmc_true_curve), axis=1)
    combined_mae = 0.5 * (sg_mae_per_sample + mmc_mae_per_sample)
    return tf.reduce_mean(combined_mae)

def sg_curve_mae(y_true_scaled, y_pred_scaled):
    y_true_unscaled = y_true_scaled * y_std + y_mean
    y_pred_unscaled = y_pred_scaled * y_std + y_mean
    sg_true_curve, sg_pred_curve, _, _ = _split_and_curves(y_true_unscaled, y_pred_unscaled)
    sg_mae_per_sample = tf.reduce_mean(tf.abs(sg_pred_curve - sg_true_curve), axis=1)
    return tf.reduce_mean(sg_mae_per_sample)

def mmc_curve_mae(y_true_scaled, y_pred_scaled):
    y_true_unscaled = y_true_scaled * y_std + y_mean
    y_pred_unscaled = y_pred_scaled * y_std + y_mean
    _, _, mmc_true_curve, mmc_pred_curve = _split_and_curves(y_true_unscaled, y_pred_unscaled)
    mmc_mae_per_sample = tf.reduce_mean(tf.abs(mmc_pred_curve - mmc_true_curve), axis=1)
    return tf.reduce_mean(mmc_mae_per_sample)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss=composite_loss,
    metrics=[coeff_rmse, coeff_mae, curve_rmse_combined, sg_curve_rmse, mmc_curve_rmse, curve_mae_combined, sg_curve_mae, mmc_curve_mae]
)

#############
# Callbacks #
#############

early_stopping_cb = tf.keras.callbacks.EarlyStopping(patience=100, restore_best_weights=True, monitor="val_loss")
reduce_lr_cb = tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.75, patience=25, min_lr=1e-6, verbose=1)
checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
    filepath="best_poly_coeff_model.keras", monitor="val_loss", save_best_only=True, verbose=1
)

# Train model
history = model.fit(
    [X_train_R, X_train_F, X_train_P],
    y_train,
    validation_data=([X_valid_R, X_valid_F, X_valid_P], y_valid),
    epochs=2000,
    batch_size=32,
    callbacks=[early_stopping_cb, reduce_lr_cb, checkpoint_cb],
    verbose=1
)

# Evaluation on test set #
y_pred_scaled = model.predict([X_test_R, X_test_F, X_test_P])
y_pred = y_scaler.inverse_transform(y_pred_scaled)
y_true = y_scaler.inverse_transform(y_test)
test_eval = model.evaluate([X_test_R, X_test_F, X_test_P], y_test, verbose=0)
print(f"Test Composite Loss (weighted coeff MSE in orig units): {test_eval[0]:.6f}")
print(f"Test Coeff RMSE (orig units): {test_eval[1]:.6f}")
print(f"Test Coeff MAE (orig units): {test_eval[2]:.6f}")
print(f"Test Curve RMSE (combined): {test_eval[3]:.6f}")
print(f"Test SG Curve RMSE: {test_eval[4]:.6f}")
print(f"Test MMC Curve RMSE: {test_eval[5]:.6f}")
print(f"Test Curve MAE (combined): {test_eval[6]:.6f}")
print(f"Test SG Curve MAE: {test_eval[7]:.6f}")
print(f"Test MMC Curve MAE: {test_eval[8]:.6f}")

y_pred_sg, y_pred_mmc = y_pred[:, :n_sg], y_pred[:, n_sg:]
y_true_sg, y_true_mmc = y_true[:, :n_sg], y_true[:, n_sg:]

def coeff_metrics(y_true_arr, y_pred_arr, label):
    rmse = np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))
    mae = mean_absolute_error(y_true_arr, y_pred_arr)
    print(f"{label} - RMSE: {rmse:.6f}, MAE: {mae:.6f}")

coeff_metrics(y_true_sg, y_pred_sg, "SG Coeffs")
coeff_metrics(y_true_mmc, y_pred_mmc, "MMC Coeffs")

plt.figure(figsize=(10, 4))
plt.plot(history.history['coeff_mae'], label='Train Coeff MAE')
plt.plot(history.history['val_coeff_mae'], label='Val Coeff MAE')
plt.xlabel('Epoch')
plt.ylabel('Coeff MAE (orig units)')
plt.legend()
plt.grid(True)
plt.margins(x=0)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(history.history['coeff_rmse'], label='Train Coeff RMSE')
plt.plot(history.history['val_coeff_rmse'], label='Val Coeff RMSE')
plt.xlabel('Epoch')
plt.ylabel('Coeff RMSE (orig units)')
plt.legend()
plt.grid(True)
plt.margins(x=0)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(history.history['loss'], label='Train Loss (composite)')
plt.plot(history.history['val_loss'], label='Val Loss (composite)')
plt.xlabel('Epoch')
plt.ylabel('Composite Loss')
plt.legend()
plt.grid(True)
plt.margins(x=0)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(history.history['curve_mae_combined'], label='Train Curve MAE (combined)')
plt.plot(history.history['val_curve_mae_combined'], label='Val Curve MAE (combined)')
plt.xlabel('Epoch')
plt.ylabel('Curve MAE (combined)')
plt.legend()
plt.grid(True)
plt.margins(x=0)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(history.history['sg_curve_mae'], label='Train SG Curve MAE')
plt.plot(history.history['val_sg_curve_mae'], label='Val SG Curve MAE')
plt.xlabel('Epoch')
plt.ylabel('SG Curve MAE')
plt.legend()
plt.grid(True)
plt.margins(x=0)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(history.history['mmc_curve_mae'], label='Train MMC Curve MAE')
plt.plot(history.history['val_mmc_curve_mae'], label='Val MMC Curve MAE')
plt.xlabel('Epoch')
plt.ylabel('MMC Curve MAE')
plt.legend()
plt.grid(True)
plt.margins(x=0)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(history.history['curve_rmse_combined'], label='Train Curve RMSE (combined)')
plt.plot(history.history['val_curve_rmse_combined'], label='Val Curve RMSE (combined)')
plt.xlabel('Epoch')
plt.ylabel('Curve RMSE (combined)')
plt.legend()
plt.grid(True)
plt.margins(x=0)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(history.history['sg_curve_rmse'], label='Train SG Curve RMSE')
plt.plot(history.history['val_sg_curve_rmse'], label='Val SG Curve RMSE')
plt.xlabel('Epoch')
plt.ylabel('SG Curve RMSE')
plt.legend()
plt.grid(True)
plt.margins(x=0)
plt.show()

plt.figure(figsize=(10, 4))
plt.plot(history.history['mmc_curve_rmse'], label='Train MMC Curve RMSE')
plt.plot(history.history['val_mmc_curve_rmse'], label='Val MMC Curve RMSE')
plt.xlabel('Epoch')
plt.ylabel('MMC Curve RMSE')
plt.legend()
plt.grid(True)
plt.margins(x=0)
plt.show()

print("Model summary:")
model.summary()