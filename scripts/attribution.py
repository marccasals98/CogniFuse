"""Integrated Gradients word attributions for a saved CogniFuse classifier.

The model is explained on the precomputed word embeddings it was trained on:
audio (wav2vec2) and text (DistilBERT), aligned one row per word. Both
modalities are attributed jointly along the straight path from an all-zero
baseline to the real input, so every word gets an audio and a text score.

Explained output: by default the logit difference ``logit[ad] - logit[cn]``
(positive attribution pushes towards AD, negative towards CN). The masks are
kept fixed; padding never appears because recordings are explained one by one.

Completeness check (IG axiom): the sum of all attributions must equal
``f(input) - f(baseline)``. The relative error is reported per recording.

Training code is reused unchanged: the checkpoint is loaded with
``scripts.evaluate.load_model`` and recordings come from a cross-validation
``fold_<k>.json`` (its validation predictions), so only unseen recordings are
explained. The saved predictions are also used to verify the checkpoint loads
correctly with this code version.

Per-word handcrafted features: when the checkpoint was trained with
``--word_handcrafted_features_dir`` (WordHandcraftedADReSSoDataset), the audio
input is [words, 768 + features]. The features are rebuilt with that dataset
class (log1p + z-score with the fold's training statistics, zeros for invalid
words), so the model sees exactly what it saw in validation. Their zero
baseline is therefore the training mean. Each feature column gets its own
attribution per word (``attr_hc_<name>``), next to ``attr_audio_embedding``
(the 768 wav2vec2 dims); ``attr_audio`` stays the sum of both. Note that the
audio LayerNorm normalises the 768 + features dims together, so a feature
column after the norm also carries a small share of the vector's mean/std; with
779 dims this mixing is minor.

Baseline (``--baseline``): ``zero`` (default) is the all-zero raw input.
``train_mean`` uses, for every word, the mean audio and text vectors over the
valid words of the fold's *training* recordings (the "average word"; its
handcrafted part is 0 after the z-score). Use ``train_mean`` for models with a
LinearAdapter: its LayerNorm receives an almost constant vector at the zero
baseline, so f(alpha) spikes violently near alpha ~ 0.01 and the attributions
would describe that artefact instead of the recording.
``cn_features`` (handcrafted models only) keeps every word's real text and
wav2vec2 embedding and replaces only its 11 handcrafted values by their mean
over the *healthy (CN)* training recordings of the fold. The reference is the
same recording spoken with healthy pauses, rhythm, pitch and loudness, so the
attributions answer "how much does this word's prosody, instead of a healthy
speaker's, push the decision" and avoid both an averaged (non-existent) word and
a reference that mixes healthy and AD speakers. Only the handcrafted columns
differ from the input, so they receive all the attribution (text and
wav2vec2 get exactly 0). This baseline is integrated on the raw inputs, with the
input LayerNorms inside the model: both path ends are real vectors, so the
norms stay smooth.
``cn_recordings`` (Expected Gradients, Erion et al. 2021) compares against
*real healthy recordings*: for every explained recording, ``--num_references``
CN training recordings of the fold (fixed per uid) are used one at a time as the
reference, with their own text, wav2vec2 and handcrafted values (only words
valid in both modalities, repeated cyclically to the explained length: word i
is compared with the reference's word i). IG is run from each reference and the
attributions are averaged, so text, audio and every feature are all measured
against healthy speakers, with real words. Completeness then reads
sum(attributions) = f(x) - mean_r f(reference_r). Handcrafted rows of words
without valid features keep their own (zero) value in the reference, so they
get no attribution. Raw-input path, like ``cn_features``.
``cn_words`` is the word-matched version: the reference keeps the same words in
the same order, each one taken from a *healthy speaker saying that same word*.
For every word, one real occurrence of it (text, wav2vec2 and handcrafted
values together) is drawn from the fold's CN training recordings; a word no
healthy speaker said gets a random healthy word instead (reported as
``reference_word_match``). This is repeated ``--num_references`` times and the
attributions are averaged (Expected Gradients with word-matched references).
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import zlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.evaluate import file_identity, load_model
from scripts.data import WordHandcraftedADReSSoDataset, make_precomputed_dataset


def gauss_legendre(steps):
    """Integration points in (0, 1) and weights summing to 1."""
    x, w = np.polynomial.legendre.leggauss(steps)
    return torch.tensor((x + 1) / 2, dtype=torch.float64), torch.tensor(w / 2, dtype=torch.float64)


def explained_output(logits, target, class_ids):
    if target == 'ad_minus_cn':
        return logits[:, class_ids['ad']] - logits[:, class_ids['cn']]
    return logits[:, class_ids[target]]


def split_input_norms(model):
    """Move the two input LayerNorms out of the loaded model instance.

    LayerNorm is scale invariant (LN(a*x) == LN(x) unless a is ~0), so on the
    straight path 0 -> x the output is flat and then jumps right next to the
    zero baseline; numerical IG misses that jump. Integrating after the norms
    keeps the same endpoints, LN(0) -> LN(x), hence the same f(x) - f(0), on a
    smooth path. Only this in-memory instance changes, never the class code.
    """
    norms = model.speech_feature_extractor_norm_layer, model.text_feature_extractor_norm_layer
    model.speech_feature_extractor_norm_layer = torch.nn.Identity()
    model.text_feature_extractor_norm_layer = torch.nn.Identity()
    return norms


def integrated_gradients(model, audio, text, masks, target, class_ids, steps, chunk):
    """Joint IG over audio and text with the all-zero raw-input baseline.

    audio/text: normalised embeddings LN(x) [tokens, dims]; the baselines are
    LN(0). masks: [2, tokens]. Returns per-element attributions for both
    modalities plus f(input) and f(baseline).
    """
    audio, audio_base = audio
    text, text_base = text
    alphas, weights = gauss_legendre(steps)
    alphas, weights = alphas.to(audio.device, audio.dtype), weights.to(audio.device, audio.dtype)
    audio_grad = torch.zeros_like(audio)
    text_grad = torch.zeros_like(text)
    for start in range(0, steps, chunk):
        a = alphas[start:start + chunk].view(-1, 1, 1)
        w = weights[start:start + chunk]
        scaled_audio = (audio_base + a * (audio - audio_base)).requires_grad_(True)
        scaled_text = (text_base + a * (text - text_base)).requires_grad_(True)
        batch_masks = masks.unsqueeze(0).expand(len(a), -1, -1)
        output = explained_output(model(scaled_audio, scaled_text, batch_masks), target, class_ids)
        grads = torch.autograd.grad((output * w).sum(), (scaled_audio, scaled_text))
        audio_grad += grads[0].sum(0)
        text_grad += grads[1].sum(0)
    with torch.no_grad():
        both = torch.stack((audio, audio_base))
        both_text = torch.stack((text, text_base))
        ends = explained_output(model(both, both_text, masks.unsqueeze(0).expand(2, -1, -1)),
                                target, class_ids)
    return ((audio - audio_base) * audio_grad, (text - text_base) * text_grad,
            ends[0].item(), ends[1].item())


def training_mean_inputs(parameters, features_dir, fold):
    """Mean audio and text model inputs over the valid words of the fold's training recordings."""
    dataset = make_precomputed_dataset(parameters, embeddings_dir=str(features_dir), split='train', fold=fold)
    audio_sum = audio_count = text_sum = text_count = 0
    for index in range(len(dataset)):
        audio, _, text, audio_mask, text_mask, *_ = dataset[index]
        audio_mask, text_mask = audio_mask.bool(), text_mask.bool()
        audio_sum = audio_sum + audio[audio_mask].sum(0)
        text_sum = text_sum + text[text_mask].sum(0)
        audio_count += int(audio_mask.sum())
        text_count += int(text_mask.sum())
    return audio_sum / audio_count, text_sum / text_count, len(dataset)


def training_cn_handcrafted_mean(parameters, features_dir, fold, handcrafted, cn_id):
    """Mean z-scored handcrafted vector over the valid words of the fold's CN training recordings."""
    dataset = make_precomputed_dataset(parameters, embeddings_dir=str(features_dir), split='train', fold=fold)
    rows, recordings = [], 0
    for index in range(len(dataset)):
        speech, label, *_ = dataset[index]
        if int(label) != cn_id:
            continue
        values, valid = handcrafted.load_handcrafted(dataset.segments[index]['uid'], speech.shape[0])
        rows.append(((values - handcrafted.handcrafted_mean) / handcrafted.handcrafted_std)[valid])
        recordings += 1
    return torch.cat(rows).mean(0), recordings


def training_cn_recordings(parameters, features_dir, fold, cn_id):
    """(uid, audio, text) model inputs of the fold's CN training recordings, valid words only."""
    dataset = make_precomputed_dataset(parameters, embeddings_dir=str(features_dir), split='train', fold=fold)
    references = []
    for index in range(len(dataset)):
        speech, label, text, speech_mask, text_mask, *_ = dataset[index]
        if int(label) != cn_id:
            continue
        valid = speech_mask.bool() & text_mask.bool()
        references.append((dataset.segments[index]['uid'], speech[valid], text[valid]))
    return references


def normalise_word(word):
    return word.lower().strip(".,?!;:'\"")


def training_cn_word_bank(parameters, features_dir, fold, cn_id):
    """word -> list of (audio, text) real occurrences in the fold's CN training recordings; plus all of them."""
    dataset = make_precomputed_dataset(parameters, embeddings_dir=str(features_dir), split='train', fold=fold)
    bank, everything = {}, []
    for index in range(len(dataset)):
        speech, label, text, speech_mask, text_mask, *_ = dataset[index]
        if int(label) != cn_id:
            continue
        uid = dataset.segments[index]['uid']
        words = read_words(features_dir, uid, speech.shape[0])
        valid = (speech_mask.bool() & text_mask.bool()).tolist()
        for position, word in enumerate(words):
            if valid[position]:
                occurrence = (speech[position], text[position])
                bank.setdefault(normalise_word(word), []).append(occurrence)
                everything.append(occurrence)
    return bank, everything


def read_words(features_dir, uid, tokens):
    metadata_path = Path(features_dir) / f'{uid}_word_metadata.json'
    if not metadata_path.is_file():
        return [''] * tokens
    words = json.loads(metadata_path.read_text())['words']
    if len(words) != tokens:
        raise ValueError(f'{uid}: {len(words)} words but {tokens} feature rows')
    return words


def load_tensor(path, kind):
    value = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(value, torch.Tensor):
        raise ValueError(f'Expected a tensor: {path}')
    return value.to(torch.float32) if kind == 'features' else value.bool()


def main(args):
    output = Path(args.output_dir).resolve()
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}; choose a new directory')
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device

    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    saved = checkpoint['settings']
    parameters = copy.deepcopy(SimpleNamespace(**saved) if isinstance(saved, dict) else saved)
    if getattr(parameters, 'dataset', None) != 'adresso':
        raise ValueError('This first version explains ADReSSo (cn/ad) checkpoints only')
    class_ids = {'cn': 0, 'ad': 1}
    model = load_model(parameters, checkpoint['model'], device)  # eval(): no dropout
    audio_norm, text_norm = split_input_norms(model)

    fold = json.loads(Path(args.fold_results).read_text())
    if Path(fold['checkpoint']).resolve() != Path(args.checkpoint).resolve():
        raise ValueError('fold_results belongs to a different checkpoint')
    recordings = fold['predictions'][:args.limit] if args.limit else fold['predictions']
    features_dir = Path(args.features_dir or parameters.precomputed_features_dir)
    audio_suffix, text_suffix = parameters.precomputed_audio_suffix, parameters.precomputed_text_suffix
    handcrafted = None
    if getattr(parameters, 'word_handcrafted_features_dir', None):
        # Same class and fold as validation: identical log1p + training z-score.
        handcrafted = WordHandcraftedADReSSoDataset(
            parameters, embeddings_dir=str(features_dir), split='val', fold=fold['fold'])
        hc_names = handcrafted.handcrafted_names
    if args.baseline == 'train_mean':
        audio_mean, text_mean, baseline_recordings = training_mean_inputs(parameters, features_dir, fold['fold'])
        print(f'Baseline: mean word over {baseline_recordings} training recordings of fold {fold["fold"]}', flush=True)
    explained = model
    if args.baseline == 'cn_features':
        if handcrafted is None:
            raise ValueError('--baseline cn_features needs a checkpoint trained with --word_handcrafted_features_dir')
        cn_mean, baseline_recordings = training_cn_handcrafted_mean(
            parameters, features_dir, fold['fold'], handcrafted, class_ids['cn'])
        print(f'Baseline: real text/audio, handcrafted = CN mean over {baseline_recordings} CN training '
              f'recordings of fold {fold["fold"]} (z-scores: {[round(v, 2) for v in cn_mean.tolist()]})', flush=True)
        # Raw-input path: the norms go back in front of the model for this baseline.
        explained = lambda a, t, m: model(audio_norm(a), text_norm(t), m)
    if args.baseline == 'cn_words':
        word_bank, all_cn_words = training_cn_word_bank(parameters, features_dir, fold['fold'], class_ids['cn'])
        baseline_recordings = sum(1 for _ in word_bank)  # distinct healthy words
        print(f'Baseline: word-matched healthy references, {len(all_cn_words)} healthy word occurrences '
              f'({baseline_recordings} distinct words) in fold {fold["fold"]}', flush=True)
        explained = lambda a, t, m: model(audio_norm(a), text_norm(t), m)
    if args.baseline == 'cn_recordings':
        cn_references = training_cn_recordings(parameters, features_dir, fold['fold'], class_ids['cn'])
        baseline_recordings = len(cn_references)
        print(f'Baseline: {args.num_references} of the {baseline_recordings} CN training recordings of fold '
              f'{fold["fold"]} per explained recording (Expected Gradients)', flush=True)
        explained = lambda a, t, m: model(audio_norm(a), text_norm(t), m)

    output.mkdir(parents=True)
    word_rows, recording_rows, mismatches = [], [], 0
    for index, record in enumerate(recordings):
        uid = record['uid']
        audio = load_tensor(features_dir / f'{uid}{audio_suffix}', 'features')
        text = load_tensor(features_dir / f'{uid}{text_suffix}', 'features')
        audio_mask = load_tensor(features_dir / f'{uid}{Path(audio_suffix).stem}_mask.pt', 'mask')
        text_mask = load_tensor(features_dir / f'{uid}{Path(text_suffix).stem}_mask.pt', 'mask')
        masks = torch.stack((audio_mask, text_mask)).to(device)
        embedding_dims = audio.shape[1]
        if handcrafted is not None:
            hc_values, hc_valid = handcrafted.load_handcrafted(uid, audio.shape[0])
            hc_raw = torch.load(Path(handcrafted.handcrafted_dir) / f'{uid}{handcrafted.SUFFIX}',
                                map_location='cpu', weights_only=True).to(torch.float32)
            hc_values = (hc_values - handcrafted.handcrafted_mean) / handcrafted.handcrafted_std
            hc_values[~hc_valid] = 0.0
            audio = torch.cat((audio, hc_values), dim=1)
        with torch.no_grad():
            if args.baseline in ('cn_recordings', 'cn_words'):
                audio, text = (audio.to(device), None), (text.to(device), None)
            elif args.baseline == 'cn_features':
                audio_base, text_base = audio.clone(), text
                audio_base[hc_valid, embedding_dims:] = cn_mean  # words without features keep their (zero) row
                audio = (audio.to(device), audio_base.to(device))
                text = (text.to(device), text_base.to(device))
            else:
                if args.baseline == 'train_mean':
                    audio_base, text_base = audio_mean.expand_as(audio), text_mean.expand_as(text)
                else:
                    audio_base, text_base = torch.zeros_like(audio), torch.zeros_like(text)
                audio = (audio_norm(audio.to(device)), audio_norm(audio_base.to(device)))
                text = (text_norm(text.to(device)), text_norm(text_base.to(device)))
            logits = explained(audio[0].unsqueeze(0), text[0].unsqueeze(0), masks.unsqueeze(0))[0]
        prediction = int(logits.argmax())
        mismatches += prediction != record['prediction']
        reference_info = {}
        if args.baseline in ('cn_recordings', 'cn_words'):
            rng = np.random.default_rng(zlib.crc32(uid.encode()))
            references = []
            if args.baseline == 'cn_recordings':
                chosen = rng.choice(len(cn_references), size=min(args.num_references, len(cn_references)), replace=False)
                for j in chosen:
                    ref_uid, ref_audio, ref_text = cn_references[j]
                    cycle = torch.arange(audio[0].shape[0]) % ref_audio.shape[0]
                    references.append((ref_uid, ref_audio[cycle], ref_text[cycle]))
            else:
                own_words = [normalise_word(w) for w in read_words(features_dir, uid, audio[0].shape[0])]
                matched = [w in word_bank for w in own_words]
                reference_info['reference_word_match'] = round(sum(matched) / max(len(matched), 1), 4)
                for r in range(args.num_references):
                    picks = []
                    for w, ok in zip(own_words, matched):
                        pool = word_bank[w] if ok else all_cn_words
                        picks.append(pool[rng.integers(len(pool))])
                    references.append((f'draw{r}', torch.stack([a for a, _ in picks]), torch.stack([t for _, t in picks])))
            attr_audio = attr_text = 0
            reference_f, reference_uids = [], []
            for ref_uid, ref_audio, ref_text in references:
                audio_base, text_base = ref_audio.to(device), ref_text.to(device)
                if handcrafted is not None:
                    no_features = (~hc_valid).to(device)
                    audio_base[no_features, embedding_dims:] = audio[0][no_features, embedding_dims:]
                ra, rt, f_input, f_ref = integrated_gradients(
                    explained, (audio[0], audio_base), (text[0], text_base), masks,
                    args.target, class_ids, args.steps, args.chunk)
                attr_audio, attr_text = attr_audio + ra, attr_text + rt
                reference_f.append(f_ref)
                reference_uids.append(ref_uid)
            attr_audio, attr_text = attr_audio / len(references), attr_text / len(references)
            f_baseline = float(np.mean(reference_f))
            reference_info = {
                'reference_prob_ad_mean': round(float(np.mean([1 / (1 + np.exp(-f)) for f in reference_f])), 6),
                'reference_uids': ' '.join(reference_uids), **reference_info}
        else:
            attr_audio, attr_text, f_input, f_baseline = integrated_gradients(
                explained, audio, text, masks, args.target, class_ids, args.steps, args.chunk)
        word_audio, word_text = attr_audio.sum(-1).cpu(), attr_text.sum(-1).cpu()
        word_embedding = attr_audio[:, :embedding_dims].sum(-1).cpu()
        word_hc = attr_audio[:, embedding_dims:].cpu()
        total = (word_audio.sum() + word_text.sum()).item()
        gap = f_input - f_baseline
        error = abs(total - gap) / max(abs(gap), 1e-8)

        words = read_words(features_dir, uid, audio_mask.shape[0])
        valid = (audio_mask & text_mask).tolist()
        for position, word in enumerate(words):
            word_rows.append({
                'uid': uid, 'label': record['label'], 'prediction': prediction,
                'position': position, 'word': word, 'valid': int(valid[position]),
                'attr_audio': round(word_audio[position].item(), 6),
                'attr_text': round(word_text[position].item(), 6),
                'attr_total': round(word_audio[position].item() + word_text[position].item(), 6),
            })
            if handcrafted is not None:
                word_rows[-1]['attr_audio_embedding'] = round(word_embedding[position].item(), 6)
                word_rows[-1]['hc_valid'] = int(hc_valid[position])
                for j, name in enumerate(hc_names):
                    word_rows[-1][f'attr_hc_{name}'] = round(word_hc[position, j].item(), 6)
                for j, name in enumerate(hc_names):
                    word_rows[-1][f'value_{name}'] = round(hc_raw[position, j].item(), 5)
        recording_rows.append({
            'uid': uid, 'label': record['label'], 'prediction': prediction,
            'saved_prediction': record['prediction'],
            'prob_ad': round(logits.softmax(-1)[class_ids['ad']].item(), 6),
            'words': len(words), 'f_input': round(f_input, 6), 'f_baseline': round(f_baseline, 6),
            'sum_audio': round(word_audio.sum().item(), 6), 'sum_text': round(word_text.sum().item(), 6),
            'completeness_rel_error': round(error, 6),
            **reference_info,
        })
        if handcrafted is not None:
            recording_rows[-1]['sum_audio_embedding'] = round(word_embedding.sum().item(), 6)
            recording_rows[-1]['sum_handcrafted'] = round(word_hc.sum().item(), 6)
        print(f'[{index + 1}/{len(recordings)}] {uid}: label={record["label"]} pred={prediction} '
              f'f(x)-f(base)={gap:.4f} sum_attr={total:.4f} rel_error={error:.2e}', flush=True)

    for name, rows in (('words.csv', word_rows), ('recordings.csv', recording_rows)):
        with open(output / name, 'w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    errors = [row['completeness_rel_error'] for row in recording_rows]
    summary = {
        'method': 'integrated_gradients',
        'baseline': {
            'zero': 'zeros (audio and text raw inputs), integrated after the input LayerNorms',
            'train_mean': f'train_mean: mean audio/text word over the {baseline_recordings} training recordings '
                          'of the fold, integrated after the input LayerNorms',
            'cn_features': f'cn_features: real text and wav2vec2 embeddings; handcrafted features set to their mean '
                           f'over the {baseline_recordings} CN training recordings of the fold; raw-input path',
            'cn_recordings': f'cn_recordings (Expected Gradients): {args.num_references} real CN training recordings of the '
                             f'fold per explained recording (of {baseline_recordings}), words cycled to its length, '
                             f'attributions averaged; raw-input path',
            'cn_words': f'cn_words (Expected Gradients, word-matched): {args.num_references} references per recording; each word '
                        f'replaced by a real occurrence of the same word from the fold\'s CN training recordings (random healthy word '
                        f'if unseen); attributions averaged; raw-input path',
        }[args.baseline],
        'target': args.target, 'steps': args.steps, 'integration': 'gauss_legendre',
        'checkpoint': file_identity(args.checkpoint), 'fold_results': str(Path(args.fold_results).resolve()),
        'features_dir': str(features_dir), 'device': device, 'recordings': len(recording_rows),
        'prediction_mismatches_vs_saved': int(mismatches),
        'completeness_rel_error_max': max(errors), 'completeness_rel_error_mean': sum(errors) / len(errors),
    }
    if handcrafted is not None:
        columns = {'text': 'attr_text', 'audio_embedding': 'attr_audio_embedding',
                   **{name: f'attr_hc_{name}' for name in hc_names}}
        summary['handcrafted_features'] = hc_names
        summary['handcrafted_features_dir'] = handcrafted.handcrafted_dir
        summary['handcrafted_baseline'] = {'cn_features': 'CN training mean of the fold',
                                           'cn_recordings': 'the real values of each healthy reference recording',
                                           'cn_words': 'the real values of a healthy speaker saying the same word'
                                           }.get(args.baseline, 'z-score 0 = training mean of the fold')
        if args.baseline == 'cn_features':
            summary['cn_handcrafted_mean_zscore'] = dict(zip(hc_names, [round(v, 4) for v in cn_mean.tolist()]))
        summary['mean_abs_attr_per_valid_word'] = {
            name: float(np.mean([abs(row[column]) for row in word_rows if row['valid']]))
            for name, column in columns.items()}
    (output / 'summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if mismatches:
        print(f'WARNING: {mismatches} predictions differ from the saved fold results', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True, help='.chkpt saved by scripts/train.py')
    parser.add_argument('--fold_results', required=True, help='fold_<k>.json of the same checkpoint')
    parser.add_argument('--output_dir', required=True, help='New directory for words.csv, recordings.csv, summary.json')
    parser.add_argument('--features_dir', default=None, help='Defaults to the checkpoint precomputed_features_dir')
    parser.add_argument('--target', default='ad_minus_cn', choices=['ad_minus_cn', 'ad', 'cn'])
    parser.add_argument('--baseline', default='zero', choices=['zero', 'train_mean', 'cn_features', 'cn_recordings', 'cn_words'],
                        help='IG reference input (see the module docstring)')
    parser.add_argument('--num_references', type=int, default=10,
                        help='cn_recordings / cn_words: healthy references per explained recording')
    parser.add_argument('--steps', type=int, default=64, help='IG integration steps')
    parser.add_argument('--chunk', type=int, default=16, help='Steps per forward/backward pass')
    parser.add_argument('--limit', type=int, default=0, help='Explain only the first N recordings (0 = all)')
    parser.add_argument('--device', default='auto', choices=['auto', 'cpu', 'cuda'])
    parser.add_argument('--threads', type=int, default=4)
    return parser.parse_args()


if __name__ == '__main__':
    main(parse_args())
