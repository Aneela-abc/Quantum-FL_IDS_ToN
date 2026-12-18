"""QTEP: Quantum Telemetry Encoding & Preprocessing.
Supports both ToN_IoT CSVs (if placed in data/raw/ton_iot/) and the included NSL-KDD
dataset (data/raw/KDDTrain+.txt), without falling back to synthetic placeholders
when real data is present.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NSL_COLUMNS = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes', 'land', 'wrong_fragment', 'urgent',
    'hot', 'num_failed_logins', 'logged_in', 'num_compromised', 'root_shell', 'su_attempted', 'num_root',
    'num_file_creations', 'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login', 'is_guest_login',
    'count', 'srv_count', 'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate', 'same_srv_rate',
    'diff_srv_rate', 'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate',
    'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate', 'dst_host_srv_diff_host_rate', 'dst_host_serror_rate',
    'dst_host_srv_serror_rate', 'dst_host_rerror_rate', 'dst_host_srv_rerror_rate', 'label', 'difficulty'
]

TOP_16_FLOW_FEATURES = [
    'duration', 'src_bytes', 'dst_bytes', 'count', 'srv_count',
    'serror_rate', 'srv_serror_rate', 'rerror_rate', 'srv_rerror_rate',
    'same_srv_rate', 'diff_srv_rate', 'srv_diff_host_rate',
    'dst_host_count', 'dst_host_srv_count', 'dst_host_same_srv_rate', 'dst_host_diff_srv_rate'
]

TON_LABEL_CANDIDATES = ['label', 'Label', 'binary_label', 'attack_label']
TON_DROP_HIGH_CARD = {
    'src_ip', 'dst_ip', 'srcip', 'dstip', 'http_uri', 'dns_query',
    'ssl_subject', 'ssl_issuer', 'http_user_agent', 'weird_addl', 'type'
}


def load_nsl_kdd(path: str | Path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"NSL-KDD file not found: {path}")
    df = pd.read_csv(path, header=None)
    cols = NSL_COLUMNS[:df.shape[1]]
    df.columns = cols
    label_col = 'label' if 'label' in df.columns else df.columns[-1]
    y = (df[label_col].astype(str).str.replace('.', '', regex=False).str.lower() != 'normal').astype(int).to_numpy()
    X = df.drop(columns=[c for c in ['label', 'difficulty'] if c in df.columns])
    return X, y


def load_ton_iot(ton_dir: str | Path, max_rows: int | None = None, seed: int = 42):
    ton_dir = Path(ton_dir)
    files = sorted(ton_dir.glob('*.csv'))
    if not files:
        raise FileNotFoundError(f"No ToN_IoT CSV files found in {ton_dir}")
    frames = []
    for f in files:
        df = pd.read_csv(f, low_memory=False)
        if any(c in df.columns for c in TON_LABEL_CANDIDATES):
            frames.append(df)
    if not frames:
        raise ValueError(f"No ToN_IoT CSV with a recognized label column in {ton_dir}")
    data = pd.concat(frames, ignore_index=True)
    label_col = next(c for c in TON_LABEL_CANDIDATES if c in data.columns)
    yraw = data[label_col]
    if yraw.dtype == object:
        s = yraw.astype(str).str.lower().str.strip()
        y = (~s.isin(['normal', 'benign', '0', '0.0'])).astype(int)
    else:
        y = (pd.to_numeric(yraw, errors='coerce').fillna(0) > 0).astype(int)
    if max_rows is not None and len(data) > max_rows:
        half = max_rows // 2
        idx0 = data[y == 0].sample(n=min(half, int((y == 0).sum())), random_state=seed).index
        idx1 = data[y == 1].sample(n=min(half, int((y == 1).sum())), random_state=seed).index
        idx = idx0.append(idx1)
        data = data.loc[idx].reset_index(drop=True)
        y = y.loc[idx].reset_index(drop=True)
    keep = [c for c in data.columns if c != label_col and c.lower() not in TON_DROP_HIGH_CARD and not c.startswith('__')]
    return data[keep].copy(), y.to_numpy(dtype=int)


def load_dataset(root: str | Path):
    """Auto-detect ToN_IoT CSVs first; otherwise load the bundled NSL-KDD dataset."""
    root = Path(root)
    ton_dir = root / 'data' / 'raw' / 'ton_iot'
    if ton_dir.exists() and any(ton_dir.glob('*.csv')):
        X, y = load_ton_iot(ton_dir)
        return X, y, 'ToN_IoT'
    nsl_path = root / 'data' / 'raw' / 'KDDTrain+.txt'
    if nsl_path.exists():
        X, y = load_nsl_kdd(nsl_path)
        return X, y, 'NSL-KDD'
    raise FileNotFoundError(
        f"No dataset found. Place ToN_IoT CSVs in {ton_dir} or NSL-KDD KDDTrain+.txt in {nsl_path}."
    )


def preprocess_qtep(X: pd.DataFrame, y: np.ndarray, test_size: float = 0.22, seed: int = 42):
    """Full QTEP preprocessing pipeline:
    1. Stratified train/test split
    2. Imputation, StandardScaler, OneHotEncoder (train-only fit)
    3. Standardized encoded feature matrix (Ztr, Zte)
    4. Quantum angle-encoded PCA embeddings (4D and 8D) bounded in (-pi, pi)
    5. 16-feature L2-normalized quantum amplitude embeddings (Amp_tr, Amp_te)
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    cat = X_train.select_dtypes(include=['object', 'category']).columns.tolist()
    num = [c for c in X_train.columns if c not in cat]

    num_pipe = Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())])
    cat_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', min_frequency=5, sparse_output=False))
    ])
    prep = ColumnTransformer([('num', num_pipe, num), ('cat', cat_pipe, cat)], remainder='drop')
    Ztr_raw = prep.fit_transform(X_train)
    Zte_raw = prep.transform(X_test)

    scaler = StandardScaler()
    Ztr = scaler.fit_transform(Ztr_raw)
    Zte = scaler.transform(Zte_raw)

    try:
        feat_names = list(prep.get_feature_names_out())
    except Exception:
        feat_names = [f"f_{i}" for i in range(Ztr.shape[1])]

    # 4-Qubit PCA angle representation
    pca4 = PCA(n_components=min(4, Ztr.shape[1]), random_state=seed)
    A4_tr = np.pi * np.tanh(StandardScaler().fit_transform(pca4.fit_transform(Ztr)) / 2.0)
    # Use consistent train-only scaling on PCA outputs
    sc4 = StandardScaler()
    p4_tr = sc4.fit_transform(pca4.transform(Ztr))
    p4_te = sc4.transform(pca4.transform(Zte))
    A4_tr = np.pi * np.tanh(p4_tr / 2.0)
    A4_te = np.pi * np.tanh(p4_te / 2.0)

    # 8-Qubit PCA angle representation
    k8 = min(8, Ztr.shape[1])
    pca8 = PCA(n_components=k8, random_state=seed)
    sc8 = StandardScaler()
    p8_tr = sc8.fit_transform(pca8.fit_transform(Ztr))
    p8_te = sc8.transform(pca8.transform(Zte))
    A8_tr = np.pi * np.tanh(p8_tr / 2.0)
    A8_te = np.pi * np.tanh(p8_te / 2.0)

    # 16-Feature Amplitude representation (2^4 = 16 amplitudes on 4 qubits)
    k16 = min(16, Ztr.shape[1])
    pca16 = PCA(n_components=k16, random_state=seed)
    p16_tr = pca16.fit_transform(Ztr)
    p16_te = pca16.transform(Zte)
    if k16 < 16:
        p16_tr = np.pad(p16_tr, ((0, 0), (0, 16 - k16)))
        p16_te = np.pad(p16_te, ((0, 0), (0, 16 - k16)))

    def l2_norm(arr):
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.where(norms < 1e-12, 1.0, norms)
        return arr / norms

    Amp_tr = l2_norm(p16_tr)
    Amp_te = l2_norm(p16_te)

    return {
        'Ztr': Ztr.astype(np.float64),
        'Zte': Zte.astype(np.float64),
        'A4_tr': A4_tr.astype(np.float64),
        'A4_te': A4_te.astype(np.float64),
        'A8_tr': A8_tr.astype(np.float64),
        'A8_te': A8_te.astype(np.float64),
        'Amp_tr': Amp_tr.astype(np.float64),
        'Amp_te': Amp_te.astype(np.float64),
        'y_train': y_train.astype(int),
        'y_test': y_test.astype(int),
        'feature_names': feat_names,
        'raw_num_sample': X_train[num[:4]].to_numpy(dtype=float) if len(num) >= 4 else Ztr[:, :4],
        'raw_num_names': num[:4] if len(num) >= 4 else feat_names[:4],
    }


def preprocess(X, y, n_components=4, seed=42):
    """Backward-compatible helper returning 4-PCA angle-squashed features."""
    res = preprocess_qtep(X, y, seed=seed)
    if n_components == 4:
        return res['A4_tr'], res['A4_te'], res['y_train'], res['y_test'], None, None, None
    elif n_components == 8:
        return res['A8_tr'], res['A8_te'], res['y_train'], res['y_test'], None, None, None
    else:
        pca = PCA(n_components=min(n_components, res['Ztr'].shape[1]), random_state=seed)
        Atr = np.pi * np.tanh(pca.fit_transform(res['Ztr']) / 2.0)
        Ate = np.pi * np.tanh(pca.transform(res['Zte']) / 2.0)
        return Atr, Ate, res['y_train'], res['y_test'], None, None, pca


def preprocess_16_features(X, y, seed=42):
    res = preprocess_qtep(X, y, seed=seed)
    return res['Amp_tr'], res['Amp_te'], res['y_train'], res['y_test'], None


def preprocess_full_hybrid(X, y, seed=42):
    res = preprocess_qtep(X, y, seed=seed)
    return res['Ztr'], res['Zte'], res['y_train'], res['y_test'], None, None


def horizontal_partition(X, y, n_clients=5, seed=42):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    parts = np.array_split(idx, n_clients)
    return [(X[p], y[p]) for p in parts]


def dirichlet_partition(X, y, n_clients=5, alpha=0.6, seed=42):
    """Non-IID Dirichlet label-skewed partition guaranteeing non-empty client shards."""
    rng = np.random.default_rng(seed)
    buckets = [[] for _ in range(n_clients)]
    for label in np.unique(y):
        idx = np.where(y == label)[0]
        rng.shuffle(idx)
        props = rng.dirichlet(np.repeat(alpha, n_clients))
        cuts = (np.cumsum(props) * len(idx)).astype(int)[:-1]
        for k, part in enumerate(np.split(idx, cuts)):
            buckets[k].extend(part.tolist())
    clients = []
    for b in buckets:
        if len(b) < 20:
            # Ensure minimum sample viability by borrowing stratified samples if shard is tiny
            extra = rng.choice(len(X), size=20 - len(b), replace=False)
            b.extend(extra.tolist())
        b = np.asarray(b)
        rng.shuffle(b)
        clients.append((X[b], y[b]))
    return clients
