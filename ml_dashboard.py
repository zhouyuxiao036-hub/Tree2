import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import io

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, confusion_matrix,
    roc_curve, mean_squared_error, mean_absolute_error, r2_score
)

from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    AdaBoostClassifier, AdaBoostRegressor
)
try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(page_title="🌲 Tree Model Dashboard", layout="wide", page_icon="🌲")

st.markdown("""
<style>
    .main-title  { font-size:2.2rem; font-weight:700; color:#2d6a4f; }
    .section-hdr { font-size:1.2rem; font-weight:600; color:#40916c; margin-top:1rem; }
    .metric-card { background:#f0fdf4; border-radius:10px; padding:16px 20px;
                   border-left:4px solid #40916c; margin-bottom:8px; }
    .stTabs [data-baseweb="tab"] { font-size:1rem; font-weight:600; }
</style>
""", unsafe_allow_html=True)

st.markdown('<p class="main-title">🌲 Tree-Based ML Dashboard</p>', unsafe_allow_html=True)
st.caption("Upload a CSV → configure features & models → compare performance visually")

# ── Helpers ───────────────────────────────────────────────────────────────────
TREE_MODELS = {
    "Decision Tree":       (DecisionTreeClassifier,    DecisionTreeRegressor),
    "Random Forest":       (RandomForestClassifier,    RandomForestRegressor),
    "Extra Trees":         (ExtraTreesClassifier,      ExtraTreesRegressor),
    "Gradient Boosting":   (GradientBoostingClassifier,GradientBoostingRegressor),
    "AdaBoost":            (AdaBoostClassifier,        AdaBoostRegressor),
}
if XGBOOST_AVAILABLE:
    TREE_MODELS["XGBoost"] = (XGBClassifier, XGBRegressor)
if LIGHTGBM_AVAILABLE:
    TREE_MODELS["LightGBM"] = (LGBMClassifier, LGBMRegressor)
if CATBOOST_AVAILABLE:
    TREE_MODELS["CatBoost"] = (CatBoostClassifier, CatBoostRegressor)

COLORS = ["#2d6a4f","#40916c","#52b788","#74c69d","#95d5b2","#b7e4c7","#d8f3dc","#1b4332"]

def auto_detect_task(series: pd.Series) -> str:
    if series.dtype == object or series.nunique() <= 10:
        return "Classification"
    return "Regression"

def encode_df(df: pd.DataFrame):
    df = df.copy()
    le_map = {}
    for col in df.select_dtypes(include="object").columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        le_map[col] = le
    return df, le_map

def make_model(name, task, params):
    cls_idx = 0 if task == "Classification" else 1
    base = TREE_MODELS[name][cls_idx]
    # filter params that the model accepts
    import inspect
    valid = inspect.signature(base.__init__).parameters
    filtered = {k: v for k, v in params.items() if k in valid}
    if name in ("XGBoost",) and task == "Classification":
        filtered.setdefault("eval_metric", "logloss")
        filtered.setdefault("use_label_encoder", False)
    if name == "CatBoost":
        filtered["verbose"] = 0
    return base(**filtered)

def plot_confusion(ax, y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", ax=ax,
                linewidths=.5, cbar=False)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")

def plot_roc(ax, y_true, y_prob, title):
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    auc = roc_auc_score(y_true, y_prob)
    ax.plot(fpr, tpr, color="#2d6a4f", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0,1],[0,1],"--", color="gray", lw=1)
    ax.fill_between(fpr, tpr, alpha=0.1, color="#52b788")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.legend(fontsize=9)

def plot_feature_importance(ax, model, feature_names, title):
    if not hasattr(model, "feature_importances_"):
        ax.text(0.5,0.5,"Not available", ha="center", va="center")
        ax.set_title(title); return
    imp = model.feature_importances_
    idx = np.argsort(imp)[-15:]
    ax.barh([feature_names[i] for i in idx], imp[idx],
            color=COLORS[2], edgecolor="white")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Importance")

def plot_residual(ax, y_true, y_pred, title):
    residuals = np.array(y_true) - np.array(y_pred)
    ax.scatter(y_pred, residuals, alpha=0.5, color=COLORS[1], s=20)
    ax.axhline(0, color="red", lw=1.5, linestyle="--")
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xlabel("Predicted"); ax.set_ylabel("Residual")

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    uploaded = st.file_uploader("Upload CSV", type=["csv"])

    if uploaded:
        df_raw = pd.read_csv(uploaded)
        st.success(f"✅ {df_raw.shape[0]} rows × {df_raw.shape[1]} cols")

        st.markdown("---")
        st.markdown("### 🎯 Target & Features")
        target_col = st.selectbox("Target column", df_raw.columns[::-1])
        feature_cols = st.multiselect(
            "Feature columns",
            [c for c in df_raw.columns if c != target_col],
            default=[c for c in df_raw.columns if c != target_col]
        )

        auto_task = auto_detect_task(df_raw[target_col])
        task = st.radio("Task type", ["Classification","Regression"], index=0 if auto_task=="Classification" else 1)

        st.markdown("---")
        st.markdown("### 🌲 Model Selection")
        selected_models = st.multiselect("Models", list(TREE_MODELS.keys()), default=list(TREE_MODELS.keys())[:3])

        st.markdown("---")
        st.markdown("### 🔧 Hyperparameters")
        test_size = st.slider("Test set size", 0.1, 0.5, 0.2, 0.05)
        n_estimators = st.slider("n_estimators (ensemble)", 50, 500, 100, 50)
        max_depth = st.select_slider("max_depth", options=["None",2,3,4,5,6,8,10,15,20], value=5)
        max_depth_val = None if max_depth == "None" else int(max_depth)
        random_state = st.number_input("Random state", value=42, step=1)

        st.markdown("---")
        run_btn = st.button("🚀 Run Models", use_container_width=True, type="primary")
    else:
        st.info("👈 Upload a CSV file to begin")
        run_btn = False

# ── Main panel ────────────────────────────────────────────────────────────────
if not uploaded:
    st.markdown("""
    ### 👋 Welcome!
    1. **Upload** a CSV file from the sidebar
    2. **Select** your target column, features, and task type
    3. **Choose** which tree models to train
    4. **Tune** hyperparameters, then hit **Run Models**
    5. **Explore** results across tabs: Metrics · Confusion / ROC · Feature Importance · Residuals
    """)
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/e/eb/Decision_Tree.jpg/800px-Decision_Tree.jpg",
             caption="Example: Decision Tree structure", width=500)
    st.stop()

if not run_btn:
    st.info("Configure settings in the sidebar, then click **🚀 Run Models**.")
    st.stop()

if not feature_cols:
    st.error("Please select at least one feature column.")
    st.stop()

if not selected_models:
    st.error("Please select at least one model.")
    st.stop()

# ── Preprocessing ─────────────────────────────────────────────────────────────
with st.spinner("Preprocessing data…"):
    df_work = df_raw[feature_cols + [target_col]].dropna()
    df_enc, _ = encode_df(df_work)

    X = df_enc[feature_cols].values
    y = df_enc[target_col].values

    if task == "Classification":
        le_y = LabelEncoder()
        y = le_y.fit_transform(y.astype(str))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=int(random_state),
        stratify=y if task == "Classification" else None
    )

# ── Training ──────────────────────────────────────────────────────────────────
results = {}
params = dict(n_estimators=n_estimators, max_depth=max_depth_val, random_state=int(random_state))

progress = st.progress(0, text="Training models…")
for i, name in enumerate(selected_models):
    try:
        model = make_model(name, task, params)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        info = {"model": model, "y_pred": y_pred}

        if task == "Classification":
            info["accuracy"]  = accuracy_score(y_test, y_pred)
            info["f1"]        = f1_score(y_test, y_pred, average="weighted")
            classes = np.unique(y)
            if len(classes) == 2 and hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:,1]
                info["roc_auc"] = roc_auc_score(y_test, y_prob)
                info["y_prob"]  = y_prob
            else:
                info["roc_auc"] = None
        else:
            info["rmse"] = np.sqrt(mean_squared_error(y_test, y_pred))
            info["mae"]  = mean_absolute_error(y_test, y_pred)
            info["r2"]   = r2_score(y_test, y_pred)

        results[name] = info
    except Exception as e:
        st.warning(f"⚠️ {name} failed: {e}")
    progress.progress((i+1)/len(selected_models), text=f"Trained {name}")

progress.empty()

if not results:
    st.error("All models failed. Check your data and settings.")
    st.stop()

st.success(f"✅ Trained {len(results)} model(s) successfully!")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 Metrics", "🔲 Confusion / ROC", "🌿 Feature Importance", "📉 Residuals"])

# ─── Tab 1: Metrics ───────────────────────────────────────────────────────────
with tab1:
    st.markdown('<p class="section-hdr">Model Performance Comparison</p>', unsafe_allow_html=True)

    if task == "Classification":
        rows = [{"Model": n, "Accuracy": f"{v['accuracy']:.4f}",
                 "F1 Score": f"{v['f1']:.4f}",
                 "ROC-AUC": f"{v['roc_auc']:.4f}" if v["roc_auc"] else "N/A"}
                for n, v in results.items()]
        df_metrics = pd.DataFrame(rows).set_index("Model")
        metric_cols = ["Accuracy","F1 Score","ROC-AUC"]
    else:
        rows = [{"Model": n, "RMSE": f"{v['rmse']:.4f}",
                 "MAE": f"{v['mae']:.4f}", "R²": f"{v['r2']:.4f}"}
                for n, v in results.items()]
        df_metrics = pd.DataFrame(rows).set_index("Model")
        metric_cols = ["RMSE","MAE","R²"]

    st.dataframe(df_metrics.style.highlight_max(axis=0, color="#d8f3dc")
                 .highlight_min(axis=0, color="#ffe0e0"), use_container_width=True)

    # Bar chart comparison
    fig, axes = plt.subplots(1, len(metric_cols), figsize=(5*len(metric_cols), 4))
    if len(metric_cols) == 1:
        axes = [axes]
    for ax, metric in zip(axes, metric_cols):
        vals = []
        names = []
        for n, v in results.items():
            raw = rows[[r["Model"]==n for r in rows][0] if isinstance(rows,list) else 0]
            val_str = df_metrics.loc[n, metric]
            if val_str == "N/A":
                continue
            vals.append(float(val_str))
            names.append(n)
        bars = ax.bar(names, vals, color=COLORS[:len(names)], edgecolor="white", width=0.6)
        ax.set_title(metric, fontsize=12, fontweight="bold")
        ax.set_ylim(0, max(vals)*1.15 if vals else 1)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    f"{val:.3f}", ha="center", fontsize=9)
        ax.tick_params(axis="x", rotation=25)
        ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

# ─── Tab 2: Confusion / ROC ───────────────────────────────────────────────────
with tab2:
    if task == "Classification":
        n_models = len(results)
        cols_per_row = min(3, n_models)

        st.markdown('<p class="section-hdr">Confusion Matrices</p>', unsafe_allow_html=True)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        if n_models == 1: axes = [axes]
        for ax, (name, info) in zip(axes, results.items()):
            plot_confusion(ax, y_test, info["y_pred"], name)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        roc_models = {n: v for n, v in results.items() if v.get("y_prob") is not None}
        if roc_models:
            st.markdown('<p class="section-hdr">ROC Curves</p>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(7, 5))
            for i, (name, info) in enumerate(roc_models.items()):
                fpr, tpr, _ = roc_curve(y_test, info["y_prob"])
                auc = info["roc_auc"]
                ax.plot(fpr, tpr, color=COLORS[i % len(COLORS)], lw=2, label=f"{name} (AUC={auc:.3f})")
            ax.plot([0,1],[0,1],"--",color="gray",lw=1)
            ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
            ax.set_title("ROC Curve Comparison", fontsize=13, fontweight="bold")
            ax.legend(fontsize=9); ax.spines[["top","right"]].set_visible(False)
            plt.tight_layout()
            st.pyplot(fig); plt.close()
        else:
            st.info("ROC curves require binary classification with probability support.")
    else:
        st.info("Confusion Matrix & ROC are only available for Classification tasks.")

# ─── Tab 3: Feature Importance ────────────────────────────────────────────────
with tab3:
    st.markdown('<p class="section-hdr">Feature Importance per Model</p>', unsafe_allow_html=True)
    n_models = len(results)
    fig, axes = plt.subplots(1, n_models, figsize=(6*n_models, 5))
    if n_models == 1: axes = [axes]
    for ax, (name, info) in zip(axes, results.items()):
        plot_feature_importance(ax, info["model"], feature_cols, name)
        ax.spines[["top","right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig); plt.close()

    # Aggregated importance heatmap
    imp_data = {}
    for name, info in results.items():
        m = info["model"]
        if hasattr(m, "feature_importances_"):
            imp_data[name] = m.feature_importances_
    if len(imp_data) > 1:
        st.markdown('<p class="section-hdr">Importance Heatmap (All Models)</p>', unsafe_allow_html=True)
        df_imp = pd.DataFrame(imp_data, index=feature_cols)
        fig, ax = plt.subplots(figsize=(max(8, len(imp_data)*2), max(5, len(feature_cols)*0.4)))
        sns.heatmap(df_imp, cmap="YlGn", annot=len(feature_cols)<=20,
                    fmt=".2f", ax=ax, linewidths=.3, cbar_kws={"shrink":.8})
        ax.set_title("Feature Importance Heatmap", fontsize=13, fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ─── Tab 4: Residuals ─────────────────────────────────────────────────────────
with tab4:
    if task == "Regression":
        st.markdown('<p class="section-hdr">Residual Plots</p>', unsafe_allow_html=True)
        n_models = len(results)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        if n_models == 1: axes = [axes]
        for ax, (name, info) in zip(axes, results.items()):
            plot_residual(ax, y_test, info["y_pred"], name)
            ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.markdown('<p class="section-hdr">Predicted vs Actual</p>', unsafe_allow_html=True)
        fig, axes = plt.subplots(1, n_models, figsize=(5*n_models, 4))
        if n_models == 1: axes = [axes]
        for ax, (name, info) in zip(axes, results.items()):
            ax.scatter(y_test, info["y_pred"], alpha=0.5, color=COLORS[1], s=20)
            lims = [min(y_test.min(), info["y_pred"].min()), max(y_test.max(), info["y_pred"].max())]
            ax.plot(lims, lims, "r--", lw=1.5)
            ax.set_title(name, fontsize=11, fontweight="bold")
            ax.set_xlabel("Actual"); ax.set_ylabel("Predicted")
            ax.spines[["top","right"]].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()
    else:
        st.info("Residual plots are available for Regression tasks only.")

# ── Download results ──────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 💾 Download Results")
buf = io.StringIO()
df_metrics.to_csv(buf)
st.download_button("⬇️ Download Metrics CSV", buf.getvalue(),
                   file_name="model_metrics.csv", mime="text/csv")
