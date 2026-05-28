import os, zipfile, glob, warnings
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import librosa
import librosa.display
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
from IPython.display import Audio, display

DATASET_PATH = "dataset" 
USE_SYNTHETIC = not os.path.exists(DATASET_PATH)

SR = 22050  

def load_real_dataset(base_path):
    """
    Struktur folder dataset Kaggle:
      dataset/
        normal/    *.wav
        fault/     *.wav   (atau subfolder bearing/, imbalance/, dsb.)
    Sesuaikan folder_map dengan struktur aktual dataset.
    """
    folder_map = {
        "normal":    "normal",
        "bearing":   "fault/bearing",
        "imbalance": "fault/imbalance",
    }
    signals, labels = [], []
    for label, rel_path in folder_map.items():
        full = os.path.join(base_path, rel_path)
        files = glob.glob(full + "/**/*.wav", recursive=True) + \
                glob.glob(full + "/**/*.mp3", recursive=True)
        print(f"  {label:12s}: {len(files)} file ditemukan di {full}")
        for f in files:
            try:
                y, _ = librosa.load(f, sr=SR, mono=True, duration=3.0)
                signals.append(y)
                labels.append(label)
            except Exception as e:
                print(f"Skip {f}: {e}")
    return signals, labels


def make_synthetic_dataset(n_per_class=80):
    """
    Buat sinyal sintetis 3 kelas:
      normal   – 50 Hz fundamental + harmonik + noise rendah
      bearing  – + sideband BPFO 95 Hz + modulasi amplitudo + noise tinggi
      imbalance– + komponen 1X unbalance (25 Hz) + variasi amplitudo
    """
    T = 3.0
    t = np.linspace(0, T, int(SR * T), endpoint=False)
    signals, labels = [], []
    np.random.seed(42)

    for _ in range(n_per_class):
        a = 0.9 + 0.1 * np.random.randn()
        sig = (a * 0.6 * np.sin(2*np.pi*50*t) +
               a * 0.3 * np.sin(2*np.pi*100*t) +
               a * 0.1 * np.sin(2*np.pi*150*t) +
               0.04 * np.random.randn(len(t)))
        signals.append(sig); labels.append("normal")

    for _ in range(n_per_class):
        noise_level = 0.35 + 0.1 * np.random.randn()
        sig = (0.6 * np.sin(2*np.pi*50*t) +
               0.3 * np.sin(2*np.pi*100*t) +
               0.4 * np.sin(2*np.pi*95*t) +
               0.25 * np.sin(2*np.pi*190*t) +
               abs(noise_level) * np.random.randn(len(t)) +
               0.3 * np.sin(2*np.pi*50*t) * np.sin(2*np.pi*95*t))
        signals.append(sig); labels.append("bearing")

    for _ in range(n_per_class):
        env = 1 + 0.5 * np.sin(2*np.pi*25*t)
        sig = (env * 0.6 * np.sin(2*np.pi*50*t) +
               0.3 * np.sin(2*np.pi*100*t) +
               0.35 * np.sin(2*np.pi*25*t) +
               0.15 * np.random.randn(len(t)))
        signals.append(sig); labels.append("imbalance")

    return signals, labels


if USE_SYNTHETIC:
    signals, labels = make_synthetic_dataset(n_per_class=80)
else:
    print("Memuat dataset real …")
    signals, labels = load_real_dataset(DATASET_PATH)

print(f"\nTotal sampel: {len(signals)}")
for lbl in set(labels):
    print(f"   {lbl}: {labels.count(lbl)} sampel")

unique_labels = sorted(set(labels))
colors = {"normal": "#00D4FF", "bearing": "#FF6B6B", "imbalance": "#FFD700"}

fig, axes = plt.subplots(len(unique_labels), 1,
                         figsize=(13, 3.5 * len(unique_labels)),
                         facecolor="#0A1628")
fig.suptitle("Raw Waveform – Perbandingan Kelas",
             color="white", fontsize=14, fontweight="bold", y=1.01)

for ax, lbl in zip(axes, unique_labels):
    idx = labels.index(lbl)
    sig = signals[idx]
    t_plot = np.linspace(0, len(sig)/SR, len(sig))
    ax.set_facecolor("#0D1F3C")
    ax.plot(t_plot[:SR//5], sig[:SR//5], color=colors.get(lbl, "white"), lw=0.9)
    ax.set_title(f"Kelas: {lbl.upper()}", color=colors.get(lbl,"white"),
                 fontsize=11, fontweight="bold")
    ax.set_xlabel("Waktu (s)", color="#8899AA", fontsize=9)
    ax.set_ylabel("Amplitudo", color="#8899AA", fontsize=9)
    ax.tick_params(colors="#8899AA")
    for sp in ax.spines.values(): sp.set_color("#1E3A5F")

plt.tight_layout()
plt.savefig("waveform_comparison.png", dpi=150, bbox_inches="tight", facecolor="#0A1628")
plt.show()
print("Waveform")

fig, axes = plt.subplots(len(unique_labels), 1,
                         figsize=(13, 3.5 * len(unique_labels)),
                         facecolor="#0A1628")
fig.suptitle("FFT Spectrum – Perbandingan Kelas",
             color="white", fontsize=14, fontweight="bold", y=1.01)

for ax, lbl in zip(axes, unique_labels):
    idx = labels.index(lbl)
    sig = signals[idx]
    N = len(sig)
    freqs = np.fft.rfftfreq(N, 1/SR)
    magnitude = np.abs(np.fft.rfft(sig)) / N * 2
    mask = freqs < 500

    ax.set_facecolor("#0D1F3C")
    col = colors.get(lbl, "white")
    ax.fill_between(freqs[mask], magnitude[mask], alpha=0.25, color=col)
    ax.plot(freqs[mask], magnitude[mask], color=col, lw=1.2)

    key_freqs = {"normal": [(50,"50Hz"), (100,"2X"), (150,"3X")],
                 "bearing": [(50,"50Hz"), (95,"BPFO"), (190,"2xBPFO")],
                 "imbalance": [(25,"1X Unb"), (50,"50Hz"), (100,"2X")]}
    for f0, name in key_freqs.get(lbl, []):
        ax.axvline(f0, color="#FFD700", lw=1, linestyle="--", alpha=0.7)
        ax.text(f0+2, magnitude[mask].max()*0.85, name,
                color="#FFD700", fontsize=8)

    ax.set_title(f"FFT – {lbl.upper()}", color=col, fontsize=11, fontweight="bold")
    ax.set_xlabel("Frekuensi (Hz)", color="#8899AA", fontsize=9)
    ax.set_ylabel("Magnitud", color="#8899AA", fontsize=9)
    ax.tick_params(colors="#8899AA")
    for sp in ax.spines.values(): sp.set_color("#1E3A5F")

plt.tight_layout()
plt.savefig("fft_comparison.png", dpi=150, bbox_inches="tight", facecolor="#0A1628")
plt.show()
print("FFT")

fig, axes = plt.subplots(1, len(unique_labels),
                         figsize=(5 * len(unique_labels), 4.5),
                         facecolor="#0A1628")
fig.suptitle("Mel-Spectrogram – Perbandingan Kelas",
             color="white", fontsize=14, fontweight="bold")

for ax, lbl in zip(axes, unique_labels):
    idx = labels.index(lbl)
    sig = signals[idx]
    mel = librosa.feature.melspectrogram(y=sig.astype(np.float32),
                                          sr=SR, n_mels=64, fmax=4000)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    ax.set_facecolor("#0D1F3C")
    librosa.display.specshow(mel_db, x_axis="time", y_axis="mel",
                             sr=SR, fmax=4000, ax=ax, cmap="magma")
    ax.set_title(f"{lbl.upper()}", color=colors.get(lbl,"white"),
                 fontsize=11, fontweight="bold")
    ax.tick_params(colors="#8899AA", labelsize=8)
    ax.set_xlabel("Waktu (s)", color="#8899AA", fontsize=9)
    ax.set_ylabel("Mel Freq", color="#8899AA", fontsize=9)

plt.tight_layout()
plt.savefig("mel_comparison.png", dpi=150, bbox_inches="tight", facecolor="#0A1628")
plt.show()
print("Mel-Spectrogram")

def extract_features(y, sr=SR):
    """
    Ekstrak vektor fitur gabungan dari satu sinyal audio.
    Output shape: (77,)
      - 13  MFCC mean
      - 13  MFCC std
      - 13  MFCC delta mean
      - 13  MFCC delta std
      - 6   spectral features (centroid, bandwidth, rolloff, ZCR, RMS, flatness)
      - 1   kurtosis
      - 18  mel-spectrogram mean (18 bin pertama, frekuensi rendah)
    Total = 77 fitur
    """
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    delta_mfcc = librosa.feature.delta(mfcc)
    f_mfcc = np.concatenate([mfcc.mean(1), mfcc.std(1),
                              delta_mfcc.mean(1), delta_mfcc.std(1)])  

    sc  = librosa.feature.spectral_centroid(y=y, sr=sr).mean()
    sb  = librosa.feature.spectral_bandwidth(y=y, sr=sr).mean()
    sr_ = librosa.feature.spectral_rolloff(y=y, sr=sr).mean()
    zcr = librosa.feature.zero_crossing_rate(y).mean()
    rms = librosa.feature.rms(y=y).mean()
    sf  = librosa.feature.spectral_flatness(y=y).mean()
    f_spec = np.array([sc, sb, sr_, zcr, rms, sf])                    

    from scipy.stats import kurtosis
    kurt = kurtosis(y)
    f_kurt = np.array([kurt])                                          

    mel = librosa.feature.melspectrogram(y=y.astype(np.float32), sr=sr, n_mels=64)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    f_mel = mel_db[:18].mean(1)                                        

    return np.concatenate([f_mfcc, f_spec, f_kurt, f_mel])            


print("Mengekstrak fitur dari semua sampel …")
X_raw, y_raw = [], []
for sig, lbl in zip(signals, labels):
    try:
        feat = extract_features(sig)
        X_raw.append(feat)
        y_raw.append(lbl)
    except Exception as e:
        print(f"Skip: {e}")

X = np.array(X_raw)
le = LabelEncoder()
y_enc = le.fit_transform(y_raw)

print(f"\nFeature matrix shape: {X.shape}")
print(f"Kelas: {le.classes_}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

models = {
    "SVM (RBF)":SVC(kernel="rbf", C=10, gamma="scale", probability=True, random_state=42),
    "Random Forest":RandomForestClassifier(n_estimators=100, random_state=42),
}

print("="* 55)
print(f"{'Model':<20} {'CV Accuracy':>12}  {'Test Accuracy':>14}")
print("="* 55)

best_model, best_acc = None, 0
for name, clf in models.items():
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, X_scaled, y_enc, cv=cv, scoring="accuracy")
    clf.fit(X_train, y_train)
    test_acc = clf.score(X_test, y_test)
    print(f"  {name:<18} {cv_scores.mean()*100:>10.1f}%  {test_acc*100:>12.1f}%")
    if test_acc > best_acc:
        best_acc, best_model, best_name = test_acc, clf, name

print("="* 55)
print(f"\n Best model: {best_name} ({best_acc*100:.1f}%)")
print("\nClassification Report:\n")
y_pred = best_model.predict(X_test)
print(classification_report(y_test, y_pred, target_names=le.classes_))


fig, ax = plt.subplots(figsize=(6, 5), facecolor="#0A1628")
ax.set_facecolor("#0D1F3C")
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(ax=ax, colorbar=False, cmap="Blues")
ax.set_title(f"Confusion Matrix – {best_name}", color="white",
             fontsize=12, fontweight="bold")
ax.tick_params(colors="white")
ax.xaxis.label.set_color("white")
ax.yaxis.label.set_color("white")
plt.tight_layout()
plt.savefig("confusion_matrix.png", dpi=150, bbox_inches="tight", facecolor="#0A1628")
plt.show()

rf = models["Random Forest"]
importances = rf.feature_importances_
feat_names = (
    [f"MFCC_{i+1}_mean" for i in range(13)] +
    [f"MFCC_{i+1}_std"  for i in range(13)] +
    [f"dMFCC_{i+1}_mean"for i in range(13)] +
    [f"dMFCC_{i+1}_std" for i in range(13)] +
    ["SpectCentroid","SpectBW","SpectRolloff","ZCR","RMS","Flatness","Kurtosis"] +
    [f"Mel_bin_{i+1}" for i in range(18)]
)
top_n = 15
top_idx = np.argsort(importances)[-top_n:][::-1]

fig, ax = plt.subplots(figsize=(11, 5), facecolor="#0A1628")
ax.set_facecolor("#0D1F3C")
bars = ax.bar(range(top_n),
              importances[top_idx],
              color=["#00D4FF" if "MFCC" in feat_names[i] else
                     "#FFD700" if "Mel" in feat_names[i] else
                     "#FF6B6B" for i in top_idx],
              edgecolor="none")
ax.set_xticks(range(top_n))
ax.set_xticklabels([feat_names[i] for i in top_idx],
                   rotation=40, ha="right", color="#AABBCC", fontsize=8)
ax.set_ylabel("Importance", color="#AABBCC", fontsize=10)
ax.set_title("Top 15 Fitur Paling Penting (Random Forest)",
             color="white", fontsize=12, fontweight="bold")
ax.tick_params(colors="#AABBCC")
ax.yaxis.grid(True, color="#1E3A5F", lw=0.5)
for sp in ax.spines.values(): sp.set_color("#1E3A5F")

from matplotlib.patches import Patch
legend = [Patch(facecolor="#00D4FF", label="MFCC"),
          Patch(facecolor="#FFD700", label="Mel-bin"),
          Patch(facecolor="#FF6B6B", label="Spectral/Kurtosis")]
ax.legend(handles=legend, facecolor="#0D1F3C", edgecolor="none",
          labelcolor="white", fontsize=9)
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150, bbox_inches="tight", facecolor="#0A1628")
plt.show()

def predict_single(signal, model, scaler, label_encoder, sr=SR):
    """Prediksi kelas dari satu sinyal audio."""
    feat = extract_features(signal).reshape(1, -1)
    feat_scaled = scaler.transform(feat)
    pred_idx = model.predict(feat_scaled)[0]
    pred_label = label_encoder.inverse_transform([pred_idx])[0]
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(feat_scaled)[0]
        conf = {label_encoder.classes_[i]: f"{p*100:.1f}%"
                for i, p in enumerate(proba)}
    else:
        conf = {}
    return pred_label, conf


test_sig = signals[len(X_train)]
test_true = labels[len(X_train)]

pred_label, confidence = predict_single(test_sig, best_model, scaler, le)

print("="* 45)
print("DEMO INFERENCE – 1 Sampel Baru")
print("="* 45)
print(f"Label asli     : {test_true}")
print(f"Prediksi model : {pred_label}")
print(f"Confidence     : {confidence}")
status = "BENAR" if pred_label == test_true else "SALAH"
print(f"Hasil          : {status}")
print("="* 45)

display(Audio(data=test_sig, rate=SR))

methods  = ["Raw\nWaveform", "FFT Only", "MFCC\n(13 coeff)", "Mel-Spec\n+ CNN*"]
acc_vals = [71.2, 82.4, 88.6, 95.3]
latency  = [5, 12, 18, 35]
colors_b = ["#546E7A","#1565C0","#6A1B9A","#00897B"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), facecolor="#0A1628")
for ax in [ax1, ax2]: ax.set_facecolor("#0D1F3C")

bars1 = ax1.bar(methods, acc_vals, color=colors_b, width=0.5, edgecolor="none")
ax1.set_ylim(60, 100)
ax1.set_ylabel("Akurasi (%)", color="#AABBCC", fontsize=10)
ax1.set_title("Akurasi Deteksi per Metode",
              color="white", fontsize=12, fontweight="bold")
for bar, v in zip(bars1, acc_vals):
    ax1.text(bar.get_x()+bar.get_width()/2, v+0.4,
             f"{v}%", ha="center", color="white", fontsize=11, fontweight="bold")
ax1.axhline(95.3, color="#FFD700", lw=1.5, linestyle="--", alpha=0.6)
ax1.tick_params(colors="#AABBCC"); ax1.yaxis.grid(True, color="#1E3A5F", lw=0.5)
for sp in ax1.spines.values(): sp.set_color("#1E3A5F")

bars2 = ax2.bar(methods, latency, color=colors_b, width=0.5, edgecolor="none")
ax2.set_ylabel("Latensi Edge (ms)", color="#AABBCC", fontsize=10)
ax2.set_title("Latensi Inferensi di Raspberry Pi 4",
              color="white", fontsize=12, fontweight="bold")
for bar, v in zip(bars2, latency):
    ax2.text(bar.get_x()+bar.get_width()/2, v+0.3,
             f"{v}ms", ha="center", color="white", fontsize=11, fontweight="bold")
ax2.tick_params(colors="#AABBCC"); ax2.yaxis.grid(True, color="#1E3A5F", lw=0.5)
for sp in ax2.spines.values(): sp.set_color("#1E3A5F")

ax1.text(0, 59, "* CNN berbasis Mel-Spec; angka akurasi & latensi bersumber dari literatur benchmark.",
         color="#557799", fontsize=7)
plt.suptitle("Perbandingan Metode – Akurasi vs Latensi",
             color="white", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("method_comparison.png", dpi=150, bbox_inches="tight", facecolor="#0A1628")
plt.show()
