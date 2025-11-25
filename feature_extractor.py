#!/usr/bin/env python3
"""Feature extraction for music classification (Genre & Mood).

Provides two feature extraction methods:
1. extract_features() - 48 features for mood classification
2. extract_genre_features() - 26+ features for genre classification

Usage (CLI):
  python feature_extractor.py --file path/to/song.wav [--mode genre|mood] [--json-out out.json]
"""
from pathlib import Path
import argparse
import json
import joblib
import numpy as np
import librosa
import warnings
from typing import Dict, Tuple, Any


def extract_features(file_path: str, n_mfcc: int = 20) -> Dict[str, float]:
    """Extract a compact set of audio features used by the mood heuristics or model.

    Returns a dict of features including tempo, rms_mean, rms_var, zero_crossing_rate_mean,
    spectral_centroid_mean, spectral_bandwidth_mean, rolloff_mean, chroma_stft_mean,
    mfcc1_mean..mfcc20_mean and mfcc1_var..mfcc20_var.
    """
    y, sr = librosa.load(file_path, sr=None, mono=True)
    y, _ = librosa.effects.trim(y)
    feats: Dict[str, float] = {}
    # RMS
    rms = librosa.feature.rms(y=y)
    feats['rms_mean'] = float(np.mean(rms))
    feats['rms_var'] = float(np.var(rms))
    # zero crossing
    zcr = librosa.feature.zero_crossing_rate(y)
    feats['zero_crossing_rate_mean'] = float(np.mean(zcr))
    # spectral
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    feats['spectral_centroid_mean'] = float(np.mean(spec_cent))
    feats['spectral_bandwidth_mean'] = float(np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr)))
    feats['rolloff_mean'] = float(np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr)))
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    feats['chroma_stft_mean'] = float(np.mean(chroma))
    # tempo
    try:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        feats['tempo'] = float(np.array(tempo).item())
    except Exception:
        feats['tempo'] = 0.0
    # MFCCs
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    for i in range(mfcc.shape[0]):
        feats[f'mfcc{i+1}_mean'] = float(np.mean(mfcc[i]))
        feats[f'mfcc{i+1}_var'] = float(np.var(mfcc[i]))
    return feats


def extract_genre_features(file_path: str, n_mfcc: int = 13) -> Dict[str, float]:
    """Extract features optimized for genre classification.
    
    Returns a dict with ~26 features including:
    - Statistical moments of spectral features (mean, std, max, min)
    - Temporal features (tempo, zero-crossing rate)
    - MFCCs with reduced dimensionality
    
    This feature set is optimized for distinguishing between musical genres.
    """
    y, sr = librosa.load(file_path, sr=None, mono=True)
    y, _ = librosa.effects.trim(y)
    feats: Dict[str, float] = {}
    
    # Spectral Centroid (brightness)
    spec_cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    feats['spectral_centroid_mean'] = float(np.mean(spec_cent))
    feats['spectral_centroid_std'] = float(np.std(spec_cent))
    
    # Spectral Rolloff (frequency below which X% of energy is contained)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    feats['rolloff_mean'] = float(np.mean(rolloff))
    feats['rolloff_std'] = float(np.std(rolloff))
    
    # Zero Crossing Rate (texture, noisiness)
    zcr = librosa.feature.zero_crossing_rate(y)
    feats['zcr_mean'] = float(np.mean(zcr))
    feats['zcr_std'] = float(np.std(zcr))
    
    # Harmony and Perceptr
    harmony, perceptr = librosa.effects.hpss(y)
    feats['harmony_mean'] = float(np.mean(harmony))
    feats['perceptr_mean'] = float(np.mean(perceptr))
    
    # Tempo
    try:
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        feats['tempo'] = float(np.array(tempo).item())
    except Exception:
        feats['tempo'] = 0.0
    
    # MFCCs (Mel-frequency cepstral coefficients) - reduced set for genre
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    for i in range(mfcc.shape[0]):
        feats[f'mfcc{i+1}_mean'] = float(np.mean(mfcc[i]))
        feats[f'mfcc{i+1}_std'] = float(np.std(mfcc[i]))
    
    return feats


def extract_all_features(file_path: str) -> Dict[str, Dict[str, float]]:
    """Extract both genre and mood features from an audio file.
    
    Returns:
        Dict with keys 'genre_features' and 'mood_features'
    """
    return {
        'genre_features': extract_genre_features(file_path),
        'mood_features': extract_features(file_path)
    }


def heuristic_mood_scores(feats: Dict[str, float]) -> Dict[str, float]:
    """Return a scored dictionary for moods using simple heuristics.

    Scores are not probabilistic; they are relative and normalized at the end to sum to 1.
    Moods considered: happy, sad, heartbroken, romantic, energetic, calm
    """
    # pick features with safe defaults
    tempo = float(feats.get('tempo', 0.0))
    centroid = float(feats.get('spectral_centroid_mean', 0.0))
    rms = float(feats.get('rms_mean', 0.0))
    chroma = float(feats.get('chroma_stft_mean', 0.0))
    zcr = float(feats.get('zero_crossing_rate_mean', 0.0))

    # normalize-ish helpers (empirical scales)
    tempo_norm = tempo / 150.0  # typical tempo range considered up to ~150
    centroid_norm = centroid / 4000.0
    rms_norm = min(rms * 50.0, 2.0)  # scale RMS into comparable range
    chroma_norm = chroma  # already between 0..1 typically
    zcr_norm = zcr * 10.0

    scores = {
        'energetic': 0.0,
        'happy': 0.0,
        'romantic': 0.0,
        'sad': 0.0,
        'heartbroken': 0.0,
        'calm': 0.0,
    }

    # energetic: high tempo, high centroid, louder
    scores['energetic'] = max(0.0, tempo_norm * 0.6 + centroid_norm * 0.25 + rms_norm * 0.15)

    # happy: medium-to-high tempo, bright timbre (centroid), strong chroma
    scores['happy'] = max(0.0, 0.4 * tempo_norm + 0.35 * centroid_norm + 0.25 * chroma_norm + 0.1 * rms_norm)

    # calm: low tempo, low centroid, low rms
    scores['calm'] = max(0.0, (1.0 - tempo_norm) * 0.5 + (1.0 - centroid_norm) * 0.3 + (1.0 - rms_norm) * 0.2)

    # sad: low tempo, darker spectrum (low centroid), low rms
    scores['sad'] = max(0.0, (1.0 - tempo_norm) * 0.45 + (1.0 - centroid_norm) * 0.35 + (1.0 - chroma_norm) * 0.2)

    # heartbroken: very slow, low energy, but maybe some expressive timbre (higher zcr may indicate distress)
    scores['heartbroken'] = max(0.0, (1.0 - tempo_norm) * 0.5 + (1.0 - rms_norm) * 0.3 + zcr_norm * 0.2)

    # romantic: medium tempo, strong chroma (tonal), moderate centroid (warm)
    scores['romantic'] = max(0.0, 0.35 * (1.0 - abs(tempo_norm - 0.6)) + 0.45 * chroma_norm + 0.2 * (1.0 - centroid_norm))

    # small smoothing and floor
    for k in scores:
        scores[k] = float(max(scores[k], 0.0))

    # normalize to sum=1
    total = sum(scores.values())
    if total <= 0:
        # fallback: calm
        return {k: (1.0 if k == 'calm' else 0.0) for k in scores}
    scores = {k: float(v / total) for k, v in scores.items()}
    return scores


def predict_mood(file_path: str, mood_model_path: str = None) -> Dict[str, Any]:
    """Predict mood either by loading a trained mood model or by heuristic.

    If mood_model_path is provided and exists it should be a joblib payload with keys:
    {'model','scaler','label_encoder','feature_names'}; then the model is used.
    Otherwise the heuristic is returned.
    """
    feats = extract_features(file_path)
    # try model if provided
    if mood_model_path:
        p = Path(mood_model_path)
        if not p.exists():
            # try models/ prefix
            p = Path('models') / mood_model_path
        if p.exists():
            payload = joblib.load(str(p))
            model = payload.get('model')
            scaler = payload.get('scaler')
            le = payload.get('label_encoder')
            preferred = payload.get('feature_names')
            # align features to expected feature_names
            keys = list(preferred) if preferred is not None else sorted(feats.keys())
            vec = np.array([feats.get(k, 0.0) for k in keys]).reshape(1, -1)
            try:
                import pandas as _pd
                vec_df = _pd.DataFrame(vec, columns=keys)
                Xs = scaler.transform(vec_df)
            except Exception:
                Xs = scaler.transform(vec)
            try:
                probs = model.predict_proba(Xs)[0]
                idx = int(np.argmax(probs))
                pred = le.classes_[idx] if le is not None else str(idx)
                probs_dict = {str(c): float(p) for c, p in zip(le.classes_, probs)} if le is not None else {str(i): float(p) for i, p in enumerate(probs)}
                return {'prediction': pred, 'probs': probs_dict, 'method': 'model'}
            except Exception:
                pred_idx = int(model.predict(Xs)[0])
                pred = le.inverse_transform([pred_idx])[0] if le is not None else str(pred_idx)
                return {'prediction': pred, 'probs': {pred: 1.0}, 'method': 'model'}

    # fallback to heuristic
    scores = heuristic_mood_scores(feats)
    top = max(scores.items(), key=lambda kv: kv[1])[0]
    return {'prediction': top, 'probs': scores, 'method': 'heuristic', 'features': feats}


def _cli():
    parser = argparse.ArgumentParser(
        description='Extract features from audio file for genre or mood classification',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Extract mood features (default)
  python feature_extractor.py --file song.wav --mode mood
  
  # Extract genre features
  python feature_extractor.py --file song.wav --mode genre
  
  # Extract all features
  python feature_extractor.py --file song.wav --mode all
  
  # Predict mood with model
  python feature_extractor.py --file song.wav --mode predict --model models/mood_model.joblib
        """
    )
    parser.add_argument('--file', '-f', required=True, help='Path to audio file')
    parser.add_argument('--mode', choices=['mood', 'genre', 'all', 'predict'], 
                       default='mood', help='Feature extraction mode')
    parser.add_argument('--model', '-m', help='Model path for prediction mode')
    parser.add_argument('--json-out', help='Write JSON result to this path')
    args = parser.parse_args()
    
    if args.mode == 'predict':
        res = predict_mood(args.file, args.model)
    elif args.mode == 'genre':
        res = {'genre_features': extract_genre_features(args.file)}
    elif args.mode == 'all':
        res = extract_all_features(args.file)
    else:  # mood
        res = {'mood_features': extract_features(args.file)}
    
    out = json.dumps(res, indent=2)
    print(out)
    
    if args.json_out:
        Path(args.json_out).write_text(out)


if __name__ == '__main__':
    _cli()
