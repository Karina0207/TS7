import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mape(y_true, y_pred, eps=1e-9):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

def make_supervised(x, lookback):
    X, y = [], []
    for i in range(lookback, len(x)):
        X.append(x[i - lookback:i])
        y.append(x[i])
    X = np.array(X)  # (samples, lookback, 1)
    y = np.array(y)  # (samples, 1)
    return X, y

def load_series(path, column_name="Купівля"):
    ext = os.path.splitext(path)[1].lower()

    if ext in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    elif ext in [".csv", ".txt"]:
        df = pd.read_csv(path)
    else:
        raise ValueError("Підтримуються тільки .xls/.xlsx/.csv")

    if column_name not in df.columns:
        raise ValueError(f"Колонка '{column_name}' не знайдена. Є: {list(df.columns)}")

    s = pd.to_numeric(df[column_name], errors="coerce").dropna().astype(float).reset_index(drop=True)
    if len(s) < 50:
        raise ValueError("Замало даних у ряді (потрібно хоча б ~50 точок).")
    return s

def plot_series(y, title, out_path):
    plt.figure(figsize=(10, 4))
    plt.plot(y)
    plt.title(title)
    plt.xlabel("t")
    plt.ylabel("value")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def plot_fit(train, test, pred_test, title, out_path):
    plt.figure(figsize=(10, 4))
    plt.plot(range(len(train)), train, label="train")
    plt.plot(range(len(train), len(train) + len(test)), test, label="test")
    plt.plot(range(len(train), len(train) + len(test)), pred_test, label="pred")
    plt.title(title)
    plt.xlabel("t")
    plt.ylabel("value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def plot_forecast(history_full, forecast, title, out_path):
    plt.figure(figsize=(10, 4))
    plt.plot(range(len(history_full)), history_full, label="history")
    plt.plot(range(len(history_full), len(history_full) + len(forecast)), forecast, label="forecast")
    plt.title(title)
    plt.xlabel("t")
    plt.ylabel("value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()

def main():
    # ====== Налаштування (можеш міняти) ======
    data_path = os.path.join("data", "Oschadbank (USD).xls")  # поклади файл сюди
    column_name = "Купівля"

    lookback = 14
    test_frac = 0.2
    epochs = 25
    batch_size = 32
    forecast_horizon = 60
    seed = 42

    out_plots = "plots_l7"
    out_results = "results_l7"
    ensure_dir(out_plots)
    ensure_dir(out_results)

    np.random.seed(seed)

    # ====== Дані ======
    y = load_series(data_path, column_name=column_name).values.reshape(-1, 1)
    n = len(y)
    n_test = int(round(n * test_frac))
    n_train = n - n_test

    y_train = y[:n_train]
    y_test = y[n_train:]

    plot_series(y.reshape(-1), f"Raw series: {column_name} (n={n})", os.path.join(out_plots, f"{column_name}_01_raw.png"))

    # ====== Масштабування на train, застосування до test ======
    scaler = MinMaxScaler()
    y_train_sc = scaler.fit_transform(y_train)
    y_all_sc = scaler.transform(y)  # для зручності побудови вікон

    # ====== Supervised (ковзне вікно) ======
    X_all, y_all = make_supervised(y_all_sc, lookback=lookback)

    # Через lookback реальний split трохи “зсувається”
    split_idx = n_train - lookback
    X_train, y_train_sup = X_all[:split_idx], y_all[:split_idx]
    X_test, y_test_sup = X_all[split_idx:], y_all[split_idx:]

    # ====== LSTM ======
    try:
        import tensorflow as tf
        from tensorflow.keras import Sequential
        from tensorflow.keras.layers import LSTM, Dense
    except Exception as e:
        raise RuntimeError("Не знайдено tensorflow. Встанови: pip install tensorflow") from e

    model = Sequential([
        LSTM(32, input_shape=(lookback, 1)),
        Dense(16, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")

    model.fit(X_train, y_train_sup, epochs=epochs, batch_size=batch_size, verbose=0)

    # ====== Прогноз на тесті ======
    pred_test_sc = model.predict(X_test, verbose=0)
    pred_test = scaler.inverse_transform(pred_test_sc)
    y_test_true = scaler.inverse_transform(y_test_sup)

    rmse_val = rmse(y_test_true, pred_test)
    mape_val = mape(y_test_true, pred_test)

    # Для графіка з train/test в “оригінальних” значеннях:
    train_for_plot = y_train.reshape(-1)
    test_for_plot = y_test.reshape(-1)

    # pred_test відповідає тестовим точкам, але без перших lookback
    pred_test_plot = pred_test.reshape(-1)
    # вирівнюємо довжину: беремо тільки ту частину тесту, яку прогнозували
    test_plot_aligned = y_test_true.reshape(-1)

    plot_fit(
        train_for_plot,
        test_plot_aligned,
        pred_test_plot,
        f"LSTM fit (lookback={lookback}) | RMSE={rmse_val:.4f}, MAPE={mape_val:.2f}%",
        os.path.join(out_plots, f"{column_name}_02_fit_test.png"),
    )

    # ====== Forecast out-of-sample ======
    history_sc = y_all_sc.copy().reshape(-1, 1)
    window = history_sc[-lookback:].reshape(1, lookback, 1)

    forecast_sc = []
    for _ in range(forecast_horizon):
        nxt = model.predict(window, verbose=0)[0, 0]
        forecast_sc.append([nxt])
        new_window = np.concatenate([window.reshape(lookback, 1)[1:], np.array([[nxt]])], axis=0)
        window = new_window.reshape(1, lookback, 1)

    forecast = scaler.inverse_transform(np.array(forecast_sc)).reshape(-1)

    plot_forecast(
        y.reshape(-1),
        forecast,
        f"LSTM forecast (+{forecast_horizon})",
        os.path.join(out_plots, f"{column_name}_03_forecast.png"),
    )

    # ====== Зберігаємо метрики ======
    res = pd.DataFrame([{
        "series": column_name,
        "n": n,
        "train": n_train,
        "test": n_test,
        "lookback": lookback,
        "epochs": epochs,
        "rmse": rmse_val,
        "mape_%": mape_val,
        "forecast_horizon": forecast_horizon
    }])
    out_xlsx = os.path.join(out_results, "metrics_lstm.xlsx")
    res.to_excel(out_xlsx, index=False)

    print("DONE")
    print(res.to_string(index=False))
    print("Plots:", os.path.abspath(out_plots))
    print("Results:", os.path.abspath(out_results))

if __name__ == "__main__":
    main()
