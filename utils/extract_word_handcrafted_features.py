"""Per-word handcrafted acoustic features aligned to packaged CTC word embeddings.

For every recording packaged by ``utils/package_word_embeddings.py`` this
writes one row per word, in exactly the same order as the word embeddings, so
the features can be fed to the model next to the audio and text embeddings
and attributed word by word. Word timings come from the CTC word windows
(step 7 metadata referenced by ``<uid>_word_metadata.json``); nothing is
re-aligned.

Features (FEATURE_NAMES), all computed with librosa on 16 kHz audio and a
10 ms frame grid:

- ``duration``: word window length (s).
- ``pause_before`` / ``pause_after``: participant silence to the previous /
  next aligned word (s; 0 for the first / last word). Time in which the
  interviewer speaks (INV turns of the official ADReSSo segmentation, when
  available) is subtracted, so an interviewer turn is not counted as a pause.
- ``chars_per_sec``: letters in the word divided by its duration.
- ``f0_mean`` / ``f0_std``: pitch (pYIN, 65-400 Hz) in semitones relative to
  the recording's median voiced pitch, so speaker sex and voice range cancel.
  Frames more than an octave from that median (pYIN octave errors) are
  dropped. 0 when the word has no usable voiced frame.
- ``voiced_frac``: fraction of the word's frames that are voiced.
- ``intensity_mean`` / ``intensity_std``: RMS level in dB relative to the
  recording's median frame level, so microphone gain cancels.
- ``spectral_centroid``: mean spectral centroid (kHz).
- ``zcr``: mean zero-crossing rate.

Jitter, shimmer and HNR are deliberately excluded: they are unreliable on
0.1-0.3 s words. Words without a valid window get an all-zero row and a False
mask entry. Values are raw (not z-scored); normalisation belongs to the
training folds.

``--feature_set hc55`` (default ``hc11`` = only the 11 above) appends the
word-level counterparts of Roger's 55 recording-level librosa/Praat features
(EXTRA_FEATURE_NAMES, 39 more, 50 in total): f0/intensity range, centroid/ZCR
std, jitter, shimmer, HNR, F1-F3 mean/std and 13 MFCC mean/std. Roger's
pause-count / speech-time features only exist per recording and are covered by
pause_before/after. Jitter/shimmer/HNR use the Praat settings fixed for the
hc55 recording-level extraction (periods 0.0001-0.02 s, unvoiced HNR frames of
-200 dB dropped); formants are averaged over voiced frames only. A value Praat
cannot compute for a word (too short, unvoiced) is filled with the median of
that feature over the recording's other words (0 if none), and the counts are
stored in metadata.json.

Outputs in ``--output_dir``: ``<uid>_word_handcrafted.pt`` (float32
[words, features]), ``<uid>_word_handcrafted_mask.pt`` (bool [words]),
``word_handcrafted_features.csv`` (all recordings, for inspection) and
``metadata.json``.
"""

from __future__ import annotations

import os

# One BLAS/OpenMP/numba thread per worker process. This must run before numpy
# or librosa are imported: otherwise every worker spawns one thread per node
# core and the parallel workers starve each other (observed: ~100x slower).
for _variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS'):
    os.environ.setdefault(_variable, '1')

import argparse
import csv
import json
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np

FEATURE_NAMES = [
    'duration', 'pause_before', 'pause_after', 'chars_per_sec',
    'f0_mean', 'f0_std', 'voiced_frac',
    'intensity_mean', 'intensity_std', 'spectral_centroid', 'zcr',
]
N_MFCC = 13
EXTRA_FEATURE_NAMES = [
    'f0_range', 'intensity_range', 'spectral_centroid_std', 'zcr_std',
    'jitter_local', 'shimmer_local', 'hnr_mean',
    *[f'formant_{k}_{s}' for k in (1, 2, 3) for s in ('mean', 'std')],
    *[f'mfcc_{k}_{s}' for k in range(1, N_MFCC + 1) for s in ('mean', 'std')],
]
FEATURE_SETS = {'hc11': FEATURE_NAMES, 'hc55': FEATURE_NAMES + EXTRA_FEATURE_NAMES}
PRAAT_PITCH_FLOOR, PRAAT_PITCH_CEILING = 75.0, 500.0
SAMPLE_RATE = 16000
HOP = 160            # 10 ms
FRAME = 1024         # 64 ms analysis window (pYIN needs >= 2 periods at 65 Hz)
F0_MIN, F0_MAX = 65.0, 400.0
MAX_SEMITONES = 12.0  # frames further than one octave from the speaker median are dropped


def frame_features(audio):
    """Frame-level pitch, voicing, level, centroid and ZCR on a 10 ms grid."""
    import librosa
    f0, voiced, _ = librosa.pyin(audio, fmin=F0_MIN, fmax=F0_MAX, sr=SAMPLE_RATE,
                                 frame_length=FRAME, hop_length=HOP, center=True)
    rms = librosa.feature.rms(y=audio, frame_length=FRAME, hop_length=HOP, center=True)[0]
    centroid = librosa.feature.spectral_centroid(y=audio, sr=SAMPLE_RATE, n_fft=FRAME,
                                                 hop_length=HOP, center=True)[0]
    zcr = librosa.feature.zero_crossing_rate(audio, frame_length=FRAME, hop_length=HOP, center=True)[0]
    frames = min(len(f0), len(rms), len(centroid), len(zcr))
    level_db = 20 * np.log10(np.maximum(rms[:frames], 1e-8))
    return {
        'f0': f0[:frames], 'voiced': voiced[:frames].astype(bool), 'level_db': level_db,
        'centroid': centroid[:frames], 'zcr': zcr[:frames],
        'times': librosa.frames_to_time(np.arange(frames), sr=SAMPLE_RATE, hop_length=HOP),
    }


def word_frames(times, start, end):
    """Indices of frames centred inside [start, end); the nearest frame for very short words."""
    inside = np.flatnonzero((times >= start) & (times < end))
    if inside.size:
        return inside
    return np.array([int(np.argmin(np.abs(times - (start + end) / 2)))])


def interviewer_intervals(word_source_path):
    """INV turns (s) from the official ADReSSo segmentation next to the transcript; None if absent."""
    path = Path(str(word_source_path).replace(f'{os.sep}text{os.sep}', f'{os.sep}segmentation{os.sep}'))
    if path == Path(word_source_path) or not path.is_file():
        return None
    with open(path, newline='') as handle:
        return [(float(row['begin']) / 1000.0, float(row['end']) / 1000.0)
                for row in csv.DictReader(handle) if row['speaker'].strip('"') == 'INV']


def participant_silence(start, end, interviewer):
    """Gap length minus the time the interviewer is speaking inside it."""
    gap = max(0.0, end - start)
    if not interviewer or gap == 0.0:
        return gap
    overlap = sum(max(0.0, min(end, b) - max(start, a)) for a, b in interviewer)
    return max(0.0, gap - overlap)


def extra_word_features(audio, frames, windows, aligned, reference_f0, reference_db):
    """EXTRA_FEATURE_NAMES for every aligned word; NaN where a value is undefined."""
    import librosa
    import parselmouth
    from parselmouth.praat import call
    times = frames['times']
    n = len(times)
    mfcc = librosa.feature.mfcc(y=audio, sr=SAMPLE_RATE, n_mfcc=N_MFCC, n_fft=FRAME,
                                hop_length=HOP, center=True)[:, :n]
    sound = parselmouth.Sound(audio.astype(np.float64), sampling_frequency=SAMPLE_RATE)
    points = call(sound, 'To PointProcess (periodic, cc)', PRAAT_PITCH_FLOOR, PRAAT_PITCH_CEILING)
    harmonicity = sound.to_harmonicity_cc(time_step=HOP / SAMPLE_RATE, minimum_pitch=PRAAT_PITCH_FLOOR)
    hnr_values = harmonicity.values[0]
    hnr_times = np.asarray(harmonicity.xs())
    formant = sound.to_formant_burg(time_step=HOP / SAMPLE_RATE)
    formants = np.array([[formant.get_value_at_time(k, t) for t in times] for k in (1, 2, 3)])

    extra = np.full((len(windows), len(EXTRA_FEATURE_NAMES)), np.nan, dtype=np.float64)
    for i in aligned:
        w = windows[i]
        start, end = float(w['audio_start_time']), float(w['audio_end_time'])
        idx = word_frames(times, start, end)
        voiced = frames['voiced'][idx] & np.isfinite(frames['f0'][idx])
        semitones = (12 * np.log2(frames['f0'][idx][voiced] / reference_f0)
                     if voiced.any() and np.isfinite(reference_f0) else np.empty(0))
        semitones = semitones[np.abs(semitones) <= MAX_SEMITONES]
        level = frames['level_db'][idx] - reference_db
        jitter = call(points, 'Get jitter (local)', start, end, 0.0001, 0.02, 1.3)
        shimmer = call([sound, points], 'Get shimmer (local)', start, end, 0.0001, 0.02, 1.3, 1.6)
        hnr = hnr_values[(hnr_times >= start) & (hnr_times < end)]
        hnr = hnr[hnr > -199]  # Praat marks unvoiced frames with -200 dB
        row = [
            float(np.ptp(semitones)) if semitones.size else 0.0,
            float(np.ptp(level)),
            float(frames['centroid'][idx].std()) / 1000.0,
            float(frames['zcr'][idx].std()),
            jitter, shimmer,
            float(hnr.mean()) if hnr.size else np.nan,
        ]
        for k in range(3):
            values = formants[k, idx][voiced]
            values = values[np.isfinite(values)]
            row += [float(values.mean()), float(values.std())] if values.size else [np.nan, np.nan]
        for k in range(N_MFCC):
            row += [float(mfcc[k, idx].mean()), float(mfcc[k, idx].std())]
        extra[i] = row
    # Undefined values -> the recording's median for that feature (0 if no word has one).
    imputed = {}
    valid_rows = extra[aligned] if aligned else extra[:0]
    for j, name in enumerate(EXTRA_FEATURE_NAMES):
        column = valid_rows[:, j]
        missing = ~np.isfinite(column)
        if missing.any():
            imputed[name] = int(missing.sum())
            fill = float(np.median(column[~missing])) if (~missing).any() else 0.0
            column[missing] = fill
            valid_rows[:, j] = column
    extra[:] = 0.0
    if aligned:
        extra[aligned] = valid_rows
    return extra.astype(np.float32), imputed


def recording_features(package_metadata_path, feature_set='hc11'):
    import librosa
    package = json.loads(Path(package_metadata_path).read_text())
    windows_metadata = json.loads(Path(package['inputs']['audio']['metadata.json']['path']).read_text())
    windows = windows_metadata['word_windows']
    if [w['word'] for w in windows] != package['words']:
        raise ValueError(f'{package["uid"]}: word windows do not match the packaged words')
    audio, _ = librosa.load(windows_metadata['audio_source']['path'], sr=SAMPLE_RATE, mono=True)
    frames = frame_features(audio)
    voiced_f0 = frames['f0'][frames['voiced'] & np.isfinite(frames['f0'])]
    reference_f0 = float(np.median(voiced_f0)) if voiced_f0.size else np.nan
    reference_db = float(np.median(frames['level_db']))
    interviewer = interviewer_intervals(windows_metadata['word_source']['path'])

    valid = [w['status'] == 'aligned' and w.get('audio_end_time') is not None
             and w['audio_end_time'] > w['audio_start_time'] for w in windows]
    valid = [ok and bool(m) for ok, m in zip(valid, package['paired_mask'])]
    aligned = [i for i, ok in enumerate(valid) if ok]
    features = np.zeros((len(windows), len(FEATURE_NAMES)), dtype=np.float32)
    rows = []
    for order, i in enumerate(aligned):
        w = windows[i]
        start, end = float(w['audio_start_time']), float(w['audio_end_time'])
        duration = end - start
        previous_end = windows[aligned[order - 1]]['audio_end_time'] if order > 0 else None
        next_start = windows[aligned[order + 1]]['audio_start_time'] if order + 1 < len(aligned) else None
        pause_before = participant_silence(previous_end, start, interviewer) if previous_end is not None else 0.0
        pause_after = participant_silence(end, next_start, interviewer) if next_start is not None else 0.0
        letters = sum(ch.isalpha() for ch in w['word'])
        idx = word_frames(frames['times'], start, end)
        voiced = frames['voiced'][idx] & np.isfinite(frames['f0'][idx])
        semitones = (12 * np.log2(frames['f0'][idx][voiced] / reference_f0)
                     if voiced.any() and np.isfinite(reference_f0) else np.empty(0))
        semitones = semitones[np.abs(semitones) <= MAX_SEMITONES]  # octave jumps are pYIN errors
        if semitones.size:
            f0_mean, f0_std = float(semitones.mean()), float(semitones.std())
        else:
            f0_mean = f0_std = 0.0
        level = frames['level_db'][idx] - reference_db
        features[i] = [
            duration, pause_before, pause_after, letters / duration,
            f0_mean, f0_std, float(voiced.mean()),
            float(level.mean()), float(level.std()),
            float(frames['centroid'][idx].mean()) / 1000.0, float(frames['zcr'][idx].mean()),
        ]
    names, imputed = FEATURE_SETS[feature_set], {}
    if feature_set != 'hc11':
        extra, imputed = extra_word_features(audio, frames, windows, aligned, reference_f0, reference_db)
        features = np.concatenate([features, extra], axis=1)
    for i, w in enumerate(windows):
        rows.append({'uid': package['uid'], 'position': i, 'word': w['word'], 'valid': int(valid[i]),
                     'start': w.get('audio_start_time'), 'end': w.get('audio_end_time'),
                     **{name: round(float(v), 5) for name, v in zip(names, features[i])}})
    if not np.isfinite(features).all():
        raise ValueError(f'{package["uid"]}: non-finite handcrafted features')
    return package['uid'], features, np.array(valid, dtype=bool), rows, {
        'reference_f0_hz': reference_f0, 'reference_level_db': reference_db,
        'audio_seconds': len(audio) / SAMPLE_RATE, 'words': len(windows), 'valid_words': int(sum(valid)),
        'interviewer_turns': None if interviewer is None else len(interviewer),
        **({'imputed_values': imputed} if feature_set != 'hc11' else {}),
    }


def worker(path, feature_set='hc11'):
    return recording_features(path, feature_set)


def main(args):
    import torch
    output = Path(args.output_dir)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    output.mkdir(parents=True, exist_ok=True)
    paths = sorted(Path(args.embeddings_dir).glob('*_word_metadata.json'))
    if args.uids:
        wanted = set(args.uids.split(','))
        paths = [p for p in paths if p.name[:-len('_word_metadata.json')] in wanted]
    if args.limit:
        paths = paths[:args.limit]
    if not paths:
        raise FileNotFoundError(f'No *_word_metadata.json in {args.embeddings_dir}')
    all_rows, recordings = [], {}
    # 'spawn' starts clean workers instead of forking a parent that already
    # initialised torch's thread pools (a known cause of hung forked workers).
    with get_context('spawn').Pool(args.workers) as pool:
        for n, (uid, features, mask, rows, info) in enumerate(pool.imap(partial(worker, feature_set=args.feature_set), map(str, paths)), 1):
            torch.save(torch.from_numpy(features), output / f'{uid}_word_handcrafted.pt')
            torch.save(torch.from_numpy(mask), output / f'{uid}_word_handcrafted_mask.pt')
            all_rows.extend(rows)
            recordings[uid] = info
            print(f'[{n}/{len(paths)}] {uid}: {info["valid_words"]}/{info["words"]} words, '
                  f'{info["audio_seconds"]:.0f} s, median f0 {info["reference_f0_hz"]:.0f} Hz', flush=True)
    with open(output / 'word_handcrafted_features.csv', 'w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    (output / 'metadata.json').write_text(json.dumps({
        'format': 'word_handcrafted_features_v1', 'feature_names': FEATURE_SETS[args.feature_set],
        'feature_set': args.feature_set,
        'embeddings_dir': str(Path(args.embeddings_dir).resolve()),
        'sample_rate': SAMPLE_RATE, 'hop_seconds': HOP / SAMPLE_RATE, 'frame_seconds': FRAME / SAMPLE_RATE,
        'f0_range_hz': [F0_MIN, F0_MAX], 'f0_max_semitones_from_median': MAX_SEMITONES, 'normalisation': 'none (raw values; z-score per training fold)',
        'recordings': recordings,
    }, indent=2))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--embeddings_dir', required=True,
                        help='Packaged word embeddings directory with <uid>_word_metadata.json files')
    parser.add_argument('--output_dir', required=True, help='New (or empty) directory for the features')
    parser.add_argument('--workers', type=int, default=int(os.environ.get('SLURM_CPUS_PER_TASK', 1)))
    parser.add_argument('--uids', default='', help='Comma-separated UIDs to process (default: all)')
    parser.add_argument('--limit', type=int, default=0, help='Process only the first N recordings')
    parser.add_argument('--feature_set', default='hc11', choices=sorted(FEATURE_SETS),
                        help='hc11: the 11 word features (default); hc55: + word-level versions of the '
                             '55 recording-level librosa/Praat features (50 in total)')
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
