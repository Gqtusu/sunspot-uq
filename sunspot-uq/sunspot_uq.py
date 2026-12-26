from __future__ import annotations

import copy
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.dates as mdates
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset


@dataclass
class Config:
    data_path: str = "SN_m_tot_V2.0.csv"
    output_dir: str = "results_sunspots_thesis_assets_cnlabels"

    # 数据处理
    stl_period: int = 24
    look_back: int = 30
    forecast_horizon: int = 1
    train_ratio: float = 0.7
    test_ratio: float = 0.1

    # 主模型参数
    batch_size: int = 16
    learning_rate: float = 1.8e-4
    weight_decay: float = 1e-5
    epochs: int = 120
    patience: int = 10
    lr_scheduler_patience: int = 5
    lr_scheduler_factor: float = 0.5
    conv_out_channels: int = 64
    kernel_size: int = 5
    hidden_size: int = 256
    dropout_rate: float = 0.5
    loss_type: str = "heteroscedastic"
    mc_samples: int = 50

    # 基线模型训练参数
    baseline_epochs: int = 60
    baseline_patience: int = 8

    # 可视化
    figure_dpi: int = 300

    # 复现
    seed: int = 42
    num_workers: int = 0


def select_dataset() -> str:
    datasets_dir = Path("datasets")
    datasets_dir.mkdir(parents=True, exist_ok=True)
    
    csv_files = sorted(datasets_dir.glob("*.csv"))
    txt_files = sorted(datasets_dir.glob("*.txt"))
    all_files = sorted(list(csv_files) + list(txt_files))
    
    if not all_files:
        print("数据集文件夹为空，请先将数据集文件放入 datasets 文件夹中。")
        print("将使用默认数据集: SN_m_tot_V2.0.csv")
        return "SN_m_tot_V2.0.csv"
    
    print("=" * 50)
    print("           可用数据集列表")
    print("=" * 50)
    for i, file_path in enumerate(all_files, 1):
        print(f"  [{i}] {file_path.name}")
    print("=" * 50)
    
    while True:
        try:
            choice = input("请输入数据集对应的数字序号: ")
            if not choice.strip():
                print("将使用默认数据集: SN_m_tot_V2.0.csv")
                return "SN_m_tot_V2.0.csv"
            
            index = int(choice) - 1
            if 0 <= index < len(all_files):
                selected = str(all_files[index])
                print(f"已选择数据集: {selected}")
                return selected
            else:
                print(f"输入无效，请输入 1-{len(all_files)} 之间的数字")
        except ValueError:
            print("输入无效，请输入数字")


def configure_matplotlib_for_chinese() -> None:
    """尽量自动适配中文字体，避免中文乱码。"""
    candidate_fonts = [
        "Microsoft YaHei",
        "SimHei",
        "SimSun",
        "Noto Sans CJK SC",
        "Noto Sans SC",
        "Source Han Sans CN",
        "Arial Unicode MS",
        "WenQuanYi Zen Hei",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for font_name in candidate_fonts:
        if font_name in available:
            plt.rcParams["font.sans-serif"] = [font_name]
            break
    else:
        plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]

    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 120


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


LEGEND_STYLE_VERTICAL_UPPER_LEFT = dict(
    loc="upper left",
    ncol=1,
    frameon=True,
    fontsize=9,
    borderpad=0.4,
    labelspacing=0.4,
    handlelength=1.6,
    handletextpad=0.6,
)


def load_and_preprocess_data(config: Config) -> Tuple[pd.DataFrame, StandardScaler, pd.DataFrame]:
    data = pd.read_csv(
        config.data_path,
        sep=";",
        header=None,
        names=["Year", "Month", "m2y", "Sunspot", "flaga", "flagb", "flagc"],
    )

    df = data[["Year", "Month", "Sunspot"]].copy()
    df["date"] = pd.to_datetime(
        df["Year"].astype(str) + "-" + df["Month"].astype(str),
        format="%Y-%m",
    )
    df = df.set_index("date")
    df = df.asfreq("MS")
    df = df.drop(columns=["Year", "Month"])

    stl_res = STL(df["Sunspot"], period=config.stl_period, robust=False).fit()
    df_decomp_raw = pd.DataFrame(
        {
            "Sunspot": df["Sunspot"].values,
            "trend": stl_res.trend.values,
            "season": stl_res.seasonal.values,
            "resid": stl_res.resid.values,
        },
        index=df.index,
    )

    df_features = df_decomp_raw.copy()
    for col in ["trend", "season", "resid"]:
        scaler = StandardScaler()
        df_features[col] = scaler.fit_transform(df_features[[col]])

    target_scaler = StandardScaler()
    df_features["Sunspot"] = target_scaler.fit_transform(df_features[["Sunspot"]])
    return df_features, target_scaler, df_decomp_raw


def create_supervised_dataset(
    features: pd.DataFrame,
    look_back: int,
    forecast_horizon: int,
) -> Tuple[np.ndarray, np.ndarray, List[pd.Timestamp]]:
    x_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    ts_index: List[pd.Timestamp] = []
    feature_cols = ["Sunspot", "trend", "season", "resid"]
    target_series = features["Sunspot"]

    max_start = len(features) - look_back - forecast_horizon + 1
    for start in range(max_start):
        end = start + look_back
        target_end = end + forecast_horizon
        x_window = features.iloc[start:end][feature_cols].values
        y_window = target_series.iloc[end:target_end].values
        x_list.append(x_window)
        y_list.append(y_window)
        ts_index.append(features.index[target_end - 1])

    x = np.array(x_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.float32)
    return x, y, ts_index


def chronological_split(
    x: np.ndarray,
    y: np.ndarray,
    indices: Sequence[pd.Timestamp],
    train_ratio: float,
    test_ratio: float,
):
    total = len(x)
    train_size = int(total * train_ratio)
    test_size = int(total * test_ratio)

    train_x = x[:train_size]
    train_y = y[:train_size]
    train_idx = np.array(indices[:train_size])

    val_x = x[train_size:-test_size]
    val_y = y[train_size:-test_size]
    val_idx = np.array(indices[train_size:-test_size])

    test_x = x[-test_size:]
    test_y = y[-test_size:]
    test_idx = np.array(indices[-test_size:])

    return train_x, train_y, val_x, val_y, test_x, test_y, train_idx, val_idx, test_idx


class TimeSeriesDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray) -> None:
        self.x = torch.tensor(np.transpose(x, (0, 2, 1)), dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        return self.x[idx], self.y[idx]


def build_dataloaders(train_x, train_y, val_x, val_y, test_x, test_y, config: Config):
    train_dataset = TimeSeriesDataset(train_x, train_y)
    val_dataset = TimeSeriesDataset(val_x, val_y)
    test_dataset = TimeSeriesDataset(test_x, test_y)
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers)
    return train_loader, val_loader, test_loader


class ProposedModel(nn.Module):
    def __init__(self, input_channels=4, hidden_size=256, dropout_rate=0.5, conv_out_channels=64, kernel_size=5, loss_type="heteroscedastic"):
        super().__init__()
        self.loss_type = loss_type
        self.conv1 = nn.Conv1d(input_channels, conv_out_channels, kernel_size=kernel_size, padding=1)
        self.dropout1 = nn.Dropout(p=dropout_rate)
        self.lstm1 = nn.LSTM(input_size=conv_out_channels, hidden_size=hidden_size, batch_first=True)
        self.dropout2 = nn.Dropout(p=dropout_rate)
        self.fc = nn.Linear(hidden_size, hidden_size)
        self.dropout3 = nn.Dropout(p=dropout_rate)
        self.mean_layer = nn.Linear(hidden_size, 1)
        if self.loss_type == "heteroscedastic":
            self.var_layer = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.dropout1(x)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm1(x)
        x = self.dropout2(x)
        x = x[:, -1, :]
        x = F.relu(self.fc(x))
        x = self.dropout3(x)
        mean = self.mean_layer(x)
        if self.loss_type == "heteroscedastic":
            log_var = self.var_layer(x)
            return mean, log_var
        return mean


class CNNBaseline(nn.Module):
    def __init__(self, input_channels=4, conv_out_channels=32, kernel_size=5, hidden_size=64, dropout_rate=0.3):
        super().__init__()
        self.conv1 = nn.Conv1d(input_channels, conv_out_channels, kernel_size=kernel_size, padding=1)
        self.conv2 = nn.Conv1d(conv_out_channels, conv_out_channels, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(conv_out_channels, hidden_size)
        self.fc2 = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.adaptive_avg_pool1d(x, 1).squeeze(-1)
        x = self.dropout(F.relu(self.fc1(x)))
        return self.fc2(x)


class LSTMBaseline(nn.Module):
    def __init__(self, input_channels=4, hidden_size=128, dropout_rate=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_channels, hidden_size=hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)
        x = self.dropout(x[:, -1, :])
        return self.fc(x)


class CNNLSTMBaseline(nn.Module):
    def __init__(self, input_channels=4, conv_out_channels=32, hidden_size=128, kernel_size=5, dropout_rate=0.3):
        super().__init__()
        self.conv = nn.Conv1d(input_channels, conv_out_channels, kernel_size=kernel_size, padding=1)
        self.dropout1 = nn.Dropout(dropout_rate)
        self.lstm = nn.LSTM(input_size=conv_out_channels, hidden_size=hidden_size, batch_first=True)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        x = F.relu(self.conv(x))
        x = self.dropout1(x)
        x = x.permute(0, 2, 1)
        x, _ = self.lstm(x)
        x = self.dropout2(x[:, -1, :])
        return self.fc(x)


def mse_loss(model, x, y_true):
    return F.mse_loss(model(x), y_true)


def heteroscedastic_loss(model, x, y_true):
    mean, log_var = model(x)
    precision = torch.exp(-log_var)
    return torch.mean(0.5 * precision * (y_true - mean) ** 2 + 0.5 * log_var)


def compute_loss(model, batch_x, batch_y, loss_type="mse"):
    if loss_type == "heteroscedastic":
        return heteroscedastic_loss(model, batch_x, batch_y)
    return mse_loss(model, batch_x, batch_y)


def train_model(model, train_loader, val_loader, device, epochs, patience, learning_rate, weight_decay, loss_type="mse", lr_scheduler_patience=5, lr_scheduler_factor=0.5, verbose=True):
    optimizer = Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", patience=lr_scheduler_patience, factor=lr_scheduler_factor)
    train_loss_history, val_loss_history = [], []
    best_val_loss = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        train_sum = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            loss = compute_loss(model, batch_x, batch_y, loss_type)
            loss.backward()
            optimizer.step()
            train_sum += loss.item()
        avg_train = train_sum / len(train_loader)
        train_loss_history.append(avg_train)

        model.eval()
        val_sum = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                loss = compute_loss(model, batch_x, batch_y, loss_type)
                val_sum += loss.item()
        avg_val = val_sum / len(val_loader)
        val_loss_history.append(avg_val)
        scheduler.step(avg_val)

        if verbose:
            print(f"Epoch {epoch+1}/{epochs} | Train: {avg_train:.6f} | Val: {avg_val:.6f}")

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_weights = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                if verbose:
                    print(f"Early stopping at epoch {epoch+1}")
                break

    model.load_state_dict(best_weights)
    return train_loss_history, val_loss_history, model


def inverse_transform_predictions(pred_mean_std, pred_epistemic_std_std, pred_aleatoric_var_std, scaler: StandardScaler):
    scale = float(scaler.scale_[0])
    mean_real = scaler.inverse_transform(pred_mean_std.reshape(-1, 1)).reshape(-1)
    epistemic_std_real = pred_epistemic_std_std.reshape(-1) * scale
    aleatoric_std_real = np.sqrt(np.maximum(pred_aleatoric_var_std.reshape(-1), 0.0)) * scale
    return mean_real, epistemic_std_real, aleatoric_std_real


def mc_predict(model, test_loader, scaler: StandardScaler, config: Config, device):
    model.train()
    all_pred_mean, all_pred_var, y_true_std = [], [], []
    with torch.no_grad():
        for repeat in range(config.mc_samples):
            repeat_means, repeat_vars = [], []
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(device)
                if repeat == 0:
                    y_true_std.append(batch_y.cpu().numpy())
                mean, log_var = model(batch_x)
                repeat_means.append(mean.cpu().numpy().reshape(-1))
                repeat_vars.append(np.exp(log_var.cpu().numpy().reshape(-1)))
            all_pred_mean.append(np.concatenate(repeat_means))
            all_pred_var.append(np.concatenate(repeat_vars))

    pred_mean_std = np.array(all_pred_mean)
    pred_var_std = np.array(all_pred_var)
    y_true_std_arr = np.concatenate(y_true_std).reshape(-1)
    y_true_real = scaler.inverse_transform(y_true_std_arr.reshape(-1, 1)).reshape(-1)

    pred_mean_std_mean = pred_mean_std.mean(axis=0)
    pred_epistemic_std_std = pred_mean_std.std(axis=0)
    pred_aleatoric_var_std = pred_var_std.mean(axis=0)
    pred_mean_real, epistemic_std_real, aleatoric_std_real = inverse_transform_predictions(pred_mean_std_mean, pred_epistemic_std_std, pred_aleatoric_var_std, scaler)
    total_std_real = np.sqrt(epistemic_std_real ** 2 + aleatoric_std_real ** 2)
    metrics = calc_metrics(y_true_real, pred_mean_real)
    return {
        "y_true": y_true_real,
        "pred_mean": pred_mean_real,
        "epistemic_std": epistemic_std_real,
        "aleatoric_std": aleatoric_std_real,
        "total_std": total_std_real,
        "metrics": metrics,
    }


def simple_predict(model, test_loader, scaler: StandardScaler, device):
    model.eval()
    y_true_std, pred_std = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            y_pred = model(batch_x)
            pred_std.append(y_pred.cpu().numpy().reshape(-1))
            y_true_std.append(batch_y.cpu().numpy().reshape(-1))
    y_true_std = np.concatenate(y_true_std)
    pred_std = np.concatenate(pred_std)
    y_true_real = scaler.inverse_transform(y_true_std.reshape(-1, 1)).reshape(-1)
    pred_real = scaler.inverse_transform(pred_std.reshape(-1, 1)).reshape(-1)
    return {"y_true": y_true_real, "pred_mean": pred_real, "metrics": calc_metrics(y_true_real, pred_real)}


def calc_metrics(y_true, y_pred):
    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
    }


def plot_data_split_schematic(raw_df: pd.DataFrame, train_end_date, val_end_date, save_path: Path, dpi=300):
    fig, ax = plt.subplots(figsize=(11.5, 4.5))

    train_color = "#5B8FF9"   # 蓝色
    val_color = "#F6BD16"     # 橙黄色
    test_color = "#61DDAA"    # 绿色

    ax.plot(raw_df.index, raw_df["Sunspot"], color="black", linewidth=1.1, label="月均太阳黑子数")
    ax.axvspan(raw_df.index[0], train_end_date, facecolor=train_color, alpha=0.25, label="训练集")
    ax.axvspan(train_end_date, val_end_date, facecolor=val_color, alpha=0.30, label="验证集")
    ax.axvspan(val_end_date, raw_df.index[-1], facecolor=test_color, alpha=0.28, label="测试集")
    ax.axvline(train_end_date, color=train_color, linestyle="--", linewidth=1.5)
    ax.axvline(val_end_date, color=test_color, linestyle="--", linewidth=1.5)

    y_min, y_max = ax.get_ylim()
    y_text = y_max - 0.08 * (y_max - y_min)
    train_mid = raw_df.index[0] + (train_end_date - raw_df.index[0]) / 2
    val_mid = train_end_date + (val_end_date - train_end_date) / 2
    test_mid = val_end_date + (raw_df.index[-1] - val_end_date) / 2

    ax.text(train_mid, y_text, "训练集", ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=train_color, alpha=0.95))
    ax.text(val_mid, y_text, "验证集", ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=val_color, alpha=0.95))
    ax.text(test_mid, y_text, "测试集", ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=test_color, alpha=0.95))

    # ax.set_title("数据集划分示意图")
    ax.set_xlabel("时间（年）")
    ax.set_ylabel("月均太阳黑子数（个）")
    ax.legend(**LEGEND_STYLE_VERTICAL_UPPER_LEFT)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def plot_sliding_window_schematic(raw_df: pd.DataFrame, look_back: int, forecast_horizon: int, save_path: Path, dpi=300, start_idx: int = 120):
    y = raw_df["Sunspot"].values
    idx = raw_df.index
    window_start = start_idx
    window_end = start_idx + look_back
    target_end = window_end + forecast_horizon
    show_start = max(0, window_start - 8)
    show_end = min(len(raw_df), target_end + 8)

    input_color = "#5B8FF9"   # 蓝色
    target_color = "#F6BD16"  # 橙黄色

    fig, ax = plt.subplots(figsize=(11.5, 4.5))
    ax.plot(idx[show_start:show_end], y[show_start:show_end], color="black", marker="o",
            markersize=4, linewidth=1.2, label="月均太阳黑子数")

    ax.axvspan(idx[window_start], idx[window_end - 1], facecolor=input_color, alpha=0.25,
               label=f"输入窗口（{look_back} 个月）")
    ax.axvspan(idx[window_end], idx[target_end - 1], facecolor=target_color, alpha=0.35,
               label=f"预测目标（{forecast_horizon} 个月）")

    ax.axvline(idx[window_end - 1], color=input_color, linestyle="--", linewidth=1.3)
    ax.axvline(idx[window_end], color=target_color, linestyle="--", linewidth=1.3)

    y_min, y_max = ax.get_ylim()
    y_text = y_max - 0.10 * (y_max - y_min)
    input_mid = idx[window_start] + (idx[window_end - 1] - idx[window_start]) / 2
    target_mid = idx[window_end] + (idx[target_end - 1] - idx[window_end]) / 2

    ax.text(input_mid, y_text, f"历史输入窗口\n长度 = {look_back} 个月", ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=input_color, alpha=0.96))
    ax.text(target_mid, y_text, f"预测目标\n步长 = {forecast_horizon} 个月", ha="center", va="center", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=target_color, alpha=0.96))

    ax.annotate("模型输入区间", xy=(input_mid, y[window_start + look_back // 2]),
                xytext=(input_mid, y[window_start + look_back // 2] + 55),
                arrowprops=dict(arrowstyle="->", color=input_color, lw=1.2),
                ha="center", color=input_color)
    ax.annotate("下一时刻预测值", xy=(idx[window_end], y[window_end]),
                xytext=(idx[window_end], y[window_end] + 55),
                arrowprops=dict(arrowstyle="->", color=target_color, lw=1.2),
                ha="center", color=target_color)

    # ax.set_title("滑动窗口样本构造示意图")
    ax.set_xlabel("时间（年-月）")
    ax.set_ylabel("月均太阳黑子数（个）")
    ax.legend(**LEGEND_STYLE_VERTICAL_UPPER_LEFT)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def _add_box(ax, x, y, w, h, text, fontsize=10, facecolor="white", edgecolor="#4C4C4C", linewidth=1.4):
    rect = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.03",
        linewidth=linewidth,
        facecolor=facecolor,
        edgecolor=edgecolor,
    )
    ax.add_patch(rect)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize)


def _add_arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.2))


def plot_model_structure_diagram(save_path: Path, dpi=300):
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6)
    ax.axis("off")

    _add_box(ax, 0.4, 2.2, 1.8, 1.1, "输入\n4 × 30")
    _add_box(ax, 2.7, 2.2, 1.9, 1.1, "一维卷积层\n4→64，k=5")
    _add_box(ax, 5.0, 2.2, 1.9, 1.1, "ReLU 激活\n+ Dropout")
    _add_box(ax, 7.3, 2.2, 1.8, 1.1, "LSTM 层\nh=256")
    _add_box(ax, 9.6, 2.2, 1.8, 1.1, "全连接层\n+ Dropout")
    _add_box(ax, 12.0, 3.4, 1.9, 1.0, "均值输出层\nμ")
    _add_box(ax, 12.0, 1.0, 1.9, 1.0, "方差输出层\nlog σ²")
    _add_box(ax, 14.3, 3.4, 1.1, 1.0, "点预测", fontsize=10)
    _add_box(ax, 14.3, 1.0, 1.1, 1.0, "偶然不确定性", fontsize=9)
    _add_box(ax, 9.6, 4.4, 1.9, 0.9, "MC Dropout\nT = 50", fontsize=9)
    _add_box(ax, 12.0, 4.4, 2.2, 0.9, "认知不确定性", fontsize=9)

    _add_arrow(ax, 2.2, 2.75, 2.7, 2.75)
    _add_arrow(ax, 4.6, 2.75, 5.0, 2.75)
    _add_arrow(ax, 6.9, 2.75, 7.3, 2.75)
    _add_arrow(ax, 9.1, 2.75, 9.6, 2.75)
    _add_arrow(ax, 11.4, 2.75, 12.0, 3.9)
    _add_arrow(ax, 11.4, 2.75, 12.0, 1.5)
    _add_arrow(ax, 13.9, 3.9, 14.3, 3.9)
    _add_arrow(ax, 13.9, 1.5, 14.3, 1.5)
    _add_arrow(ax, 10.55, 3.3, 10.55, 4.4)
    _add_arrow(ax, 11.5, 4.85, 12.0, 4.85)

    # ax.set_title("CNN-LSTM 概率预测模型结构图", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def _style_axis(ax, use_date: bool = False):
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.8)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["right"].set_linewidth(1.0)
    ax.spines["top"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.tick_params(axis="both", labelsize=9)
    if use_date:
        locator = mdates.AutoDateLocator(minticks=5, maxticks=8)
        formatter = mdates.DateFormatter("%Y")
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(formatter)


def _metric_text(metrics: dict) -> str:
    return f"RMSE = {metrics['rmse']:.4f}\nMAE = {metrics['mae']:.4f}\n$R^2$ = {metrics['r2']:.4f}"


def plot_loss_curves(train_loss_history, val_loss_history, save_path: Path, dpi=300):
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    epochs = np.arange(1, len(train_loss_history) + 1)
    train_loss_history = np.asarray(train_loss_history)
    val_loss_history = np.asarray(val_loss_history)

    ax.plot(epochs, train_loss_history, linewidth=2.0, label="训练损失")
    ax.plot(epochs, val_loss_history, linewidth=2.0, label="验证损失")

    best_epoch = int(np.argmin(val_loss_history)) + 1
    best_val = float(np.min(val_loss_history))
    ax.scatter([best_epoch], [best_val], s=45, zorder=5, label="最佳验证点")
    ax.annotate(f"最佳轮次 = {best_epoch} 轮\n验证损失 = {best_val:.4f}",
                xy=(best_epoch, best_val),
                xytext=(best_epoch + max(2, len(epochs) * 0.08), best_val + 0.08),
                arrowprops=dict(arrowstyle="->", lw=1.0),
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.95))

    ax.set_xlabel("训练轮次（轮）")
    ax.set_ylabel("损失值（无量纲）")
    # ax.set_title("训练集与验证集损失变化曲线")
    _style_axis(ax, use_date=False)
    ax.legend(loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def plot_stl_decomposition(df_decomp_raw: pd.DataFrame, save_path: Path, dpi=300):
    fig, axes = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
    cols = ["Sunspot", "trend", "season", "resid"]
    titles = ["原始序列", "趋势项", "季节项", "残差项"]
    ylabels = ["月均太阳黑子数（个）", "趋势项（个）", "季节项（个）", "残差项（个）"]
    for ax, col, title, ylabel in zip(axes, cols, titles, ylabels):
        ax.plot(df_decomp_raw.index, df_decomp_raw[col], linewidth=1.0)
        ax.set_ylabel(ylabel)
        # ax.set_title(title, fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.4)
    axes[-1].set_xlabel("时间（年）")
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def plot_prediction_interval(results, test_index, save_path: Path, dpi=300):
    x = np.arange(len(results["pred_mean"])) if test_index is None else pd.to_datetime(test_index)
    lower = results["pred_mean"] - 2 * results["total_std"]
    upper = results["pred_mean"] + 2 * results["total_std"]

    fig, ax = plt.subplots(figsize=(11.4, 6.0))
    ax.plot(x, results["y_true"], color="black", linewidth=1.9, label="真实值")
    ax.plot(x, results["pred_mean"], color="#1f77b4", linewidth=1.8, label="预测均值")
    ax.fill_between(x, lower, upper, color="#9ecae1", alpha=0.35, label="预测区间（均值 ± 2σ）")

    ax.set_xlabel("测试时间（年）" if test_index is not None else "测试样本序号（个）")
    ax.set_ylabel("月均太阳黑子数（个）")
    # ax.set_title("测试集真实值、预测均值及预测区间对比图")
    _style_axis(ax, use_date=test_index is not None)
    ax.legend(loc="upper left", frameon=True)

    ax.text(0.98, 0.96, _metric_text(results["metrics"]),
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.95))

    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def plot_uncertainty_components(results, test_index, save_path: Path, dpi=300):
    x = np.arange(len(results["pred_mean"])) if test_index is None else pd.to_datetime(test_index)
    epistemic = results["epistemic_std"]
    aleatoric = results["aleatoric_std"]
    total = results["total_std"]

    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    ax.plot(x, epistemic, color="#4e79a7", linewidth=1.8, label="认知不确定性")
    ax.plot(x, aleatoric, color="#f28e2b", linewidth=1.8, label="偶然不确定性")
    ax.plot(x, total, color="#e15759", linewidth=2.0, label="总不确定性")
    ax.fill_between(x, 0, total, color="#e15759", alpha=0.10)

    peak_idx = int(np.argmax(total))
    ax.annotate(f"最大总不确定性 = {total[peak_idx]:.2f}",
                xy=(x[peak_idx], total[peak_idx]),
                xytext=(x[peak_idx], total[peak_idx] + max(total) * 0.18),
                arrowprops=dict(arrowstyle="->", lw=1.0),
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.95))

    ax.set_xlabel("测试时间（年）" if test_index is not None else "测试样本序号（个）")
    ax.set_ylabel("不确定性幅值（个）")
    # ax.set_title("测试集不确定性分量变化图")
    _style_axis(ax, use_date=test_index is not None)
    ax.legend(loc="upper left", ncol=3, frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def plot_absolute_error_curve(results, test_index, save_path: Path, dpi=300):
    abs_err = np.abs(results["y_true"] - results["pred_mean"])
    x = np.arange(len(abs_err)) if test_index is None else pd.to_datetime(test_index)
    mae = float(np.mean(abs_err))
    max_idx = int(np.argmax(abs_err))

    fig, ax = plt.subplots(figsize=(11.4, 5.2))
    ax.plot(x, abs_err, color="#d62728", linewidth=1.8, label="绝对误差")
    ax.axhline(mae, color="#444444", linestyle="--", linewidth=1.3, label=f"平均绝对误差 = {mae:.2f}")
    ax.fill_between(x, 0, abs_err, color="#f4a6a6", alpha=0.20)

    ax.annotate(f"最大误差 = {abs_err[max_idx]:.2f}",
                xy=(x[max_idx], abs_err[max_idx]),
                xytext=(x[max_idx], abs_err[max_idx] + max(abs_err) * 0.14),
                arrowprops=dict(arrowstyle="->", lw=1.0),
                fontsize=9,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.95))

    ax.set_xlabel("测试时间（年）" if test_index is not None else "测试样本序号（个）")
    ax.set_ylabel("绝对误差（个）")
    # ax.set_title("测试集绝对误差变化曲线")
    _style_axis(ax, use_date=test_index is not None)
    ax.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def plot_truth_vs_prediction_scatter(results, save_path: Path, dpi=300):
    y_true = results["y_true"]
    y_pred = results["pred_mean"]
    low = min(y_true.min(), y_pred.min())
    high = max(y_true.max(), y_pred.max())

    fig, ax = plt.subplots(figsize=(6.8, 6.8))
    ax.scatter(y_true, y_pred, alpha=0.60, s=28, color="#4e79a7", edgecolors="none", label="样本点")
    ax.plot([low, high], [low, high], color="#d62728", linestyle="--", linewidth=1.5, label="理想参考线：y = x")

    ax.set_xlabel("真实值（个）")
    ax.set_ylabel("预测值（个）")
    # ax.set_title("测试集真实值与预测值散点对比图")
    _style_axis(ax, use_date=False)
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    ax.legend(
    loc="upper left",
    frameon=True,
    fontsize=9,
    borderpad=0.4,
    labelspacing=0.4,
    handlelength=1.6,
    handletextpad=0.6)

    ax.text(0.97, 0.95, _metric_text(results["metrics"]),
        transform=ax.transAxes, ha="right", va="top", fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.95))
    plt.tight_layout()
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close()

  
def save_metrics(results, save_path: Path):
    metrics = results["metrics"]
    df = pd.DataFrame({
        "指标": ["RMSE", "MAE", "R²"],
        "数值": [metrics["rmse"], metrics["mae"], metrics["r2"]],
        "单位": ["个", "个", "无量纲"],
        "说明": ["均方根误差", "平均绝对误差", "决定系数"],
    })
    df["数值"] = df["数值"].map(lambda x: round(float(x), 4))
    df.to_csv(save_path, index=False, encoding="utf-8-sig")


def save_prediction_table(results, test_index, save_path: Path):
    lower = results["pred_mean"] - 2 * results["total_std"]
    upper = results["pred_mean"] + 2 * results["total_std"]
    abs_err = np.abs(results["y_true"] - results["pred_mean"])
    df = pd.DataFrame({
        "日期": pd.to_datetime(test_index),
        "真实值（个）": results["y_true"],
        "预测均值（个）": results["pred_mean"],
        "下界_95%（个）": lower,
        "上界_95%（个）": upper,
        "认知不确定性（个）": results["epistemic_std"],
        "偶然不确定性（个）": results["aleatoric_std"],
        "总不确定性（个）": results["total_std"],
        "绝对误差（个）": abs_err,
    })
    df.to_csv(save_path, index=False, encoding="utf-8-sig")


def arima_baseline(raw_df: pd.DataFrame, all_target_dates, test_idx):
    series = raw_df["Sunspot"].copy()
    test_len = len(test_idx)
    train_val_series = series.loc[: pd.to_datetime(all_target_dates[-test_len - 1])]
    model = ARIMA(train_val_series, order=(5, 1, 0))
    fitted = model.fit()
    pred = fitted.forecast(steps=test_len)
    y_true = series.loc[pd.to_datetime(test_idx)].values
    y_pred = pred.values[:test_len]
    return {"y_true": y_true, "pred_mean": y_pred, "metrics": calc_metrics(y_true, y_pred)}


def train_baseline_deep_model(model, train_loader, val_loader, test_loader, scaler, config: Config, device):
    _, _, trained = train_model(
        model,
        train_loader,
        val_loader,
        device=device,
        epochs=config.baseline_epochs,
        patience=config.baseline_patience,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        loss_type="mse",
        lr_scheduler_patience=config.lr_scheduler_patience,
        lr_scheduler_factor=config.lr_scheduler_factor,
        verbose=False,
    )
    return simple_predict(trained, test_loader, scaler, device)


def save_comparison_table(comparison_rows: List[Dict[str, float]], save_path: Path):
    df = pd.DataFrame(comparison_rows).copy()
    df = df.rename(columns={"RMSE": "RMSE（个）", "MAE": "MAE（个）", "R2": "R²（无量纲）"})

    for col in ["RMSE（个）", "MAE（个）", "R²（无量纲）"]:
        df[col] = df[col].map(lambda x: round(float(x), 4))

    # 正文简洁版表5-2：仅保留核心列
    concise_df = df[["模型", "RMSE（个）", "MAE（个）", "R²（无量纲）"]].copy()
    concise_df.to_csv(save_path, index=False, encoding="utf-8-sig")

    # 详细分析版表5-2：保留排序与最优标记，适合附录或过程分析
    detailed_df = concise_df.copy()
    detailed_df["RMSE排序"] = detailed_df["RMSE（个）"].rank(method="min", ascending=True).astype(int)
    detailed_df["MAE排序"] = detailed_df["MAE（个）"].rank(method="min", ascending=True).astype(int)
    detailed_df["R²排序"] = detailed_df["R²（无量纲）"].rank(method="min", ascending=False).astype(int)

    best_rmse = detailed_df["RMSE（个）"].min()
    best_mae = detailed_df["MAE（个）"].min()
    best_r2 = detailed_df["R²（无量纲）"].max()
    detailed_df["最优指标标记"] = detailed_df.apply(
        lambda row: "；".join(filter(None, [
            "RMSE最优" if row["RMSE（个）"] == best_rmse else "",
            "MAE最优" if row["MAE（个）"] == best_mae else "",
            "R²最优" if row["R²（无量纲）"] == best_r2 else "",
        ])) if any([
            row["RMSE（个）"] == best_rmse,
            row["MAE（个）"] == best_mae,
            row["R²（无量纲）"] == best_r2,
        ]) else "-",
        axis=1,
    )
    detailed_path = save_path.with_name(save_path.stem + "_detailed" + save_path.suffix)
    detailed_df.to_csv(detailed_path, index=False, encoding="utf-8-sig")




def export_table_preview_png(
    df: pd.DataFrame,
    title: str,
    save_path: Path,
    col_width_scale: float = 1.2,
    bold_rules: dict | None = None,
):
    rows, cols = df.shape
    fig_width = max(8.2, cols * col_width_scale)
    fig_height = max(1.9, 0.42 * (rows + 1.6))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    show_df = df.copy()
    table = ax.table(
        cellText=show_df.values,
        colLabels=show_df.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1.0, 1.18)

    for (r, c), cell in table.get_celld().items():
        cell.set_linewidth(0.7)
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#EAF2F8")
        else:
            cell.set_facecolor("white")

    # 按列对最优值加粗，适合正文简洁版表格
    if bold_rules:
        col_index = {name: idx for idx, name in enumerate(show_df.columns)}
        for col_name, mode in bold_rules.items():
            if col_name not in show_df.columns:
                continue
            series = pd.to_numeric(show_df[col_name], errors="coerce")
            target = series.min() if mode == "min" else series.max()
            for row_idx, value in enumerate(series.tolist(), start=1):
                if pd.notna(value) and value == target:
                    table[(row_idx, col_index[col_name])].set_text_props(weight="bold")

    # ax.set_title(title, fontsize=11.5, pad=4)
    plt.tight_layout(pad=0.6)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()

def main():
    config = Config()
    
    selected_data_path = select_dataset()
    config.data_path = selected_data_path
    
    configure_matplotlib_for_chinese()
    set_seed(config.seed)
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(asdict(config))

    df_features, target_scaler, df_decomp_raw = load_and_preprocess_data(config)
    x, y, ts_idx = create_supervised_dataset(df_features, config.look_back, config.forecast_horizon)
    train_x, train_y, val_x, val_y, test_x, test_y, train_idx, val_idx, test_idx = chronological_split(
        x, y, ts_idx, config.train_ratio, config.test_ratio
    )
    print(f"Train/Val/Test sizes: {len(train_x)}/{len(val_x)}/{len(test_x)}")

    train_loader, val_loader, test_loader = build_dataloaders(train_x, train_y, val_x, val_y, test_x, test_y, config)

    # 论文示意图
    plot_stl_decomposition(df_decomp_raw, output_dir / "fig_3_1_stl_decomposition.png", config.figure_dpi)
    plot_data_split_schematic(df_decomp_raw, train_idx[-1], val_idx[-1], output_dir / "fig_3_2_data_split_schematic.png", config.figure_dpi)
    plot_sliding_window_schematic(df_decomp_raw, config.look_back, config.forecast_horizon, output_dir / "fig_3_3_sliding_window_schematic.png", config.figure_dpi)
    plot_model_structure_diagram(output_dir / "fig_4_1_model_structure.png", config.figure_dpi)

    # 主模型
    proposed = ProposedModel(
        input_channels=4,
        hidden_size=config.hidden_size,
        dropout_rate=config.dropout_rate,
        conv_out_channels=config.conv_out_channels,
        kernel_size=config.kernel_size,
        loss_type=config.loss_type,
    ).to(device)

    train_loss, val_loss, proposed = train_model(
        proposed,
        train_loader,
        val_loader,
        device=device,
        epochs=config.epochs,
        patience=config.patience,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        loss_type=config.loss_type,
        lr_scheduler_patience=config.lr_scheduler_patience,
        lr_scheduler_factor=config.lr_scheduler_factor,
        verbose=True,
    )

    plot_loss_curves(train_loss, val_loss, output_dir / "fig_6_1_loss_curve.png", config.figure_dpi)
    proposed_results = mc_predict(proposed, test_loader, target_scaler, config, device)
    plot_prediction_interval(proposed_results, test_idx, output_dir / "fig_6_2_prediction_interval.png", config.figure_dpi)
    plot_uncertainty_components(proposed_results, test_idx, output_dir / "fig_6_3_uncertainty_components.png", config.figure_dpi)
    plot_absolute_error_curve(proposed_results, test_idx, output_dir / "fig_6_4_absolute_error_curve.png", config.figure_dpi)
    plot_truth_vs_prediction_scatter(proposed_results, output_dir / "fig_6_5_truth_vs_prediction_scatter.png", config.figure_dpi)
    save_metrics(proposed_results, output_dir / "table_6_1_metrics.csv")
    save_prediction_table(proposed_results, test_idx, output_dir / "table_6_1_prediction_details.csv")

    metrics_df = pd.read_csv(output_dir / "table_6_1_metrics.csv")
    export_table_preview_png(
        metrics_df,
        "表6-1 本文模型测试结果汇总",
        output_dir / "table_6_1_metrics_preview.png",
        col_width_scale=1.45,
    )

    # 基线对比
    comparison_rows = []

    arima_results = arima_baseline(df_decomp_raw, ts_idx, test_idx)
    comparison_rows.append({"模型": "ARIMA", "RMSE": arima_results["metrics"]["rmse"], "MAE": arima_results["metrics"]["mae"], "R2": arima_results["metrics"]["r2"]})

    cnn_results = train_baseline_deep_model(CNNBaseline().to(device), train_loader, val_loader, test_loader, target_scaler, config, device)
    comparison_rows.append({"模型": "CNN", "RMSE": cnn_results["metrics"]["rmse"], "MAE": cnn_results["metrics"]["mae"], "R2": cnn_results["metrics"]["r2"]})

    lstm_results = train_baseline_deep_model(LSTMBaseline().to(device), train_loader, val_loader, test_loader, target_scaler, config, device)
    comparison_rows.append({"模型": "LSTM", "RMSE": lstm_results["metrics"]["rmse"], "MAE": lstm_results["metrics"]["mae"], "R2": lstm_results["metrics"]["r2"]})

    cnn_lstm_results = train_baseline_deep_model(CNNLSTMBaseline().to(device), train_loader, val_loader, test_loader, target_scaler, config, device)
    comparison_rows.append({"模型": "CNN-LSTM", "RMSE": cnn_lstm_results["metrics"]["rmse"], "MAE": cnn_lstm_results["metrics"]["mae"], "R2": cnn_lstm_results["metrics"]["r2"]})

    comparison_rows.append({"模型": "本文模型", "RMSE": proposed_results["metrics"]["rmse"], "MAE": proposed_results["metrics"]["mae"], "R2": proposed_results["metrics"]["r2"]})
    save_comparison_table(comparison_rows, output_dir / "table_6_2_model_comparison.csv")
    comparison_df = pd.read_csv(output_dir / "table_6_2_model_comparison.csv")
    export_table_preview_png(
        comparison_df,
        "表6-2 不同模型预测性能对比",
        output_dir / "table_6_2_model_comparison_preview.png",
        col_width_scale=1.25,
        bold_rules={"RMSE（个）": "min", "MAE（个）": "min", "R²（无量纲）": "max"},
    )

    comparison_detailed_df = pd.read_csv(output_dir / "table_6_2_model_comparison_detailed.csv")
    export_table_preview_png(
        comparison_detailed_df,
        "表6-2（分析版）不同模型预测性能对比",
        output_dir / "table_6_2_model_comparison_detailed_preview.png",
        col_width_scale=1.15,
    )

    # 兼容命名
    plot_prediction_interval(proposed_results, test_idx, output_dir / "prediction_interval.png", config.figure_dpi)
    plot_uncertainty_components(proposed_results, test_idx, output_dir / "uncertainty_components.png", config.figure_dpi)
    plot_absolute_error_curve(proposed_results, test_idx, output_dir / "absolute_error_curve.png", config.figure_dpi)
    plot_truth_vs_prediction_scatter(proposed_results, output_dir / "truth_vs_prediction_scatter.png", config.figure_dpi)
    plot_loss_curves(train_loss, val_loss, output_dir / "loss_curve.png", config.figure_dpi)
    plot_stl_decomposition(df_decomp_raw, output_dir / "stl_decomposition.png", config.figure_dpi)

    pd.Series(asdict(config)).to_csv(output_dir / "config.csv", encoding="utf-8-sig")
    with open(output_dir / "figure_table_index.txt", "w", encoding="utf-8") as f:
        f.write("图3-1 月度太阳黑子序列及 STL 分解结果图 -> fig_3_1_stl_decomposition.png\n")
        f.write("图3-2 数据集时间顺序划分示意图 -> fig_3_2_data_split_schematic.png\n")
        f.write("图3-3 滑动窗口样本构造示意图 -> fig_3_3_sliding_window_schematic.png\n")
        f.write("图4-1 CNN-LSTM 概率预测模型结构图 -> fig_4_1_model_structure.png\n")
        f.write("图6-1 训练集与验证集损失变化曲线 -> fig_6_1_loss_curve.png\n")
        f.write("图6-2 测试集真实值、预测均值及预测区间对比图 -> fig_6_2_prediction_interval.png\n")
        f.write("图6-3 测试集不确定性分量变化图 -> fig_6_3_uncertainty_components.png\n")
        f.write("图6-4 测试集绝对误差变化曲线 -> fig_6_4_absolute_error_curve.png\n")
        f.write("图6-5 测试集真实值与预测值散点对比图 -> fig_6_5_truth_vs_prediction_scatter.png\n")
        f.write("表6-1 本文模型测试结果汇总 -> table_6_1_metrics.csv\n")
        f.write("表6-1 预览图 -> table_6_1_metrics_preview.png\n")
        f.write("表6-2 不同模型预测性能对比 -> table_6_2_model_comparison.csv\n")
        f.write("表6-2 预览图 -> table_6_2_model_comparison_preview.png\n")
        f.write("表6-2 分析版CSV -> table_6_2_model_comparison_detailed.csv\n")
        f.write("表6-2 分析版预览图 -> table_6_2_model_comparison_detailed_preview.png\n")
    print(f"All outputs saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
