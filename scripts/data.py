"""Data loading utilities for PPA subtype classification.

This module is designed for the precomputed-feature workflow used by the
WAB/PPA project. It:

* read the project CSV directly;
* keep patient-level train/validation separation;
* split every recording into fixed, overlapping windows;
* treat every window as an independent dataset item;
* load the raw waveform for that window;
* transcribe that same window with Whisper and cache the transcription;
* return ``waveform, label, transcription_tokens``.

Typical use::

    train_dataset = ADDataset(
        train_labels_path="/path/to/labels.csv",
        audio_dir="/path/to/WAB_samples",
        input_parameters=parameters,
        window_secs=14,
        stride_secs=7,
        split="train",
        fold=0,
    )

    val_dataset = ADDataset(
        validation_labels_path="/path/to/labels.csv",
        audio_dir="/path/to/WAB_samples",
        input_parameters=parameters,
        window_secs=14,
        stride_secs=7,
        split="val",
        fold=0,
        augmentation_prob=0,
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=8,
        shuffle=True,
        collate_fn=train_dataset.collate_fn,
    )
"""


from __future__ import annotations

from torch.utils import data
from torch.nn.utils.rnn import pad_sequence

import copy
import hashlib
import json
import logging
import os
import random
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import librosa
import numpy as np
import pandas as pd
import torch
import torchaudio

if __package__:
    from .adresso import ADReSSoIndex, ADRESSO_LABELS, UNLABELED
else:
    from adresso import ADReSSoIndex, ADRESSO_LABELS, UNLABELED

try:
    import whisper
except ImportError:
    whisper = None

try:
    from augmentation import DataAugmentator
except ImportError:
    DataAugmentator = None


# ---------------------------------------------------------------------
#region Logging

# Set logging config

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
logger_formatter = logging.Formatter(
    fmt = '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt = '%y-%m-%d %H:%M:%S',
    )

# Set a logging stream handler
logger_stream_handler = logging.StreamHandler()
logger_stream_handler.setLevel(logging.INFO)
logger_stream_handler.setFormatter(logger_formatter)

# Add handlers
logger.addHandler(logger_stream_handler)
#endregion
# ---------------------------------------------------------------------

class ADDataset(data.Dataset):
    """PPA dataset based on overlapping raw-audio windows.

    Each dataset item corresponds to one fixed-duration segment, not to one
    complete recording. For example, with ``window_secs=14`` and
    ``stride_secs=7`` a recording is represented by windows beginning at
    0, 7, 14, 21, ... seconds.

    Expected CSV columns for the current project:

    * first unnamed column: audio filename;
    * ``NHC ID HSP``: patient identifier;
    * ``DX_Pilar``: diagnosis.

    Parameters
    ----------
    train_labels_path / validation_labels_path:
        Path to ``labels.csv`` for the requested split.
    audio_dir:
        Directory containing the .alac, .wav and .mp3 recordings.
    input_parameters:
        Project parameter object. It must at least provide ``sample_rate`` and
        ``text_feature_extractor``.
    window_secs:
        Duration of every segment in seconds.
    stride_secs:
        Distance in seconds between consecutive segment starts.
    split:
        ``"train"`` or ``"val"``/``"validation"``/``"test"``.
    fold:
        Validation fold index. When ``None``, folds 0..79% are used for train
        and the remaining folds for validation, preserving the previous 80/20
        behaviour.
    num_folds:
        Number of patient-level folds.
    target_classes:
        Diagnoses included in the task. Defaults to the three PPA subtypes.
    ignore_labels:
        Extra diagnosis values to exclude.
    augmentation_prob:
        Probability of augmenting a returned training waveform.
    whisper_model_name:
        Whisper model used when a cached segment transcription is unavailable.
    whisper_language:
        Language passed to Whisper. Defaults to Spanish.
    transcription_cache_dir:
        Optional explicit cache directory. By default it is created inside
        ``audio_dir`` using the window and stride values.
    """


    def __init__(
        self,
        input_parameters,
        audio_dir,
        split="train",
        fold=None,
        num_folds=5,
        target_classes=None,
        ignore_labels=None,
    ):
        self.parameters = copy.deepcopy(input_parameters)

        self.split = split.lower()
        if self.split == "train":
            self.labels_path = self.parameters.train_labels_path
        else:
            self.labels_path = self.parameters.validation_labels_path
        self.audio_dir = audio_dir
        self.window_secs = float(self.parameters.window_secs)
        self.stride_secs = float(self.parameters.stride_secs)
        self.fold = fold
        self.num_folds = int(self.parameters.num_folds)
        augmentation_parameter = (
            "training_augmentation_prob"
            if self.split == "train"
            else "evaluation_augmentation_prob"
        )
        self.augmentation_prob = float(
            getattr(
                self.parameters,
                augmentation_parameter,
                getattr(self.parameters, "augmentation_prob", 0.0),
            )
        )
        self.whisper_model_name = self.parameters.whisper_model_name
        self.whisper_language = self.parameters.whisper_language
        self.whisper_model = None
        self.tokenizer = None
        # CUDA cannot be initialized safely in DataLoader's default forked
        # workers. Keep on-demand transcription on CPU when workers are used;
        # the classifier can still train on CUDA in the parent process.
        self.whisper_device = torch.device(
            "cpu"
            if int(getattr(self.parameters, "num_workers", 0)) > 0
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.random_seed = int(self.parameters.random_seed)

        transcription_cache_dir = self.parameters.transcription_cache_dir

        # Transform the window from seconds to number of samples:
        self.window_samples = int(round(self.window_secs * self.parameters.sample_rate))

        if self.window_secs <= 0:
            raise ValueError("window_secs must be greater than zero.")
        if self.stride_secs <= 0:
            raise ValueError("stride_secs must be greater than zero.")
        if self.num_folds < 2:
            raise ValueError("num_folds must be at least 2.")
        if self.split not in {"train", "val", "validation", "test"}:
            raise ValueError(
                "split must be 'train', 'val', 'validation', or 'test'."
            )
        if target_classes is None:
            target_classes = ["lvPPA", "nfPPA", "svPPA"]
        if ignore_labels is None:
            ignore_labels = []

        self.target_classes = [
            label for label in target_classes if label not in ignore_labels
        ]
        # maps each class to a class id.
        self.label_map = {
            label: class_id
            for class_id, label in enumerate(self.target_classes)
        }
        self.label_names = list(self.target_classes)
        self.num_classes = len(self.label_map)
        if self.num_classes == 0:
            raise ValueError("No target classes remain after applying ignore_labels.")

        # Folder where dataset stores and reuses Whisper transcriptions.
        if transcription_cache_dir is None:
            transcription_cache_dir = os.path.join(
                self.audio_dir,
                f"trans_w{self._format_number(self.window_secs)}_"
                f"s{self.stride_secs:.2f}",
            )
        self.transcription_cache_dir = transcription_cache_dir
        os.makedirs(self.transcription_cache_dir, exist_ok=True)

        if self.augmentation_prob > 0:
            self.init_data_augmentator()

        if int(getattr(self.parameters, "num_workers", 0)) == 0:
            self.init_text_feature_extractor_tokenizer()
        else:
            logger.info(
                "Deferring tokenizer loading until first use. "
                "Whisper loads only for transcription cache misses."
            )

        labels_df = self.load_and_prepare_csv()
        self.df = self.create_patient_split(labels_df)
        self.segments = self.build_segments()

        self.num_files = len(self.segments)
        self.class_counts = self.compute_class_counts()

        logger.info("Label map: %s", self.label_map)
        logger.info(
            "[%s] Loaded %d recordings and created %d segments: %s",
            self.split,
            len(self.df),
            self.num_files,
            self.class_counts,
        )

    # -----------------------------------------------------------------
    # Dataset preparation
    # -----------------------------------------------------------------

    @staticmethod
    def _format_number(value):
        """Format integer-valued seconds without a trailing decimal."""
        return str(int(value)) if float(value).is_integer() else str(value)

    @staticmethod
    def _find_column(df, preferred_names, default=None):
        """Find a CSV column using exact or case-insensitive matching."""
        for name in preferred_names:
            if name in df.columns:
                return name

        normalized_columns = {
            str(column).strip().lower(): column for column in df.columns
        }
        for name in preferred_names:
            normalized_name = str(name).strip().lower()
            if normalized_name in normalized_columns:
                return normalized_columns[normalized_name]

        if default is not None:
            return default

        raise KeyError(
            f"Could not find any of {preferred_names}. "
            f"Available columns: {list(df.columns)}"
        )

    def load_and_prepare_csv(self):
        """Read labels.csv, standardize columns, and keep target diagnoses."""
        labels_df = pd.read_csv(self.labels_path)

        if labels_df.empty:
            raise ValueError(f"The labels CSV is empty: {self.labels_path}")

        filename_column = self._find_column(
            labels_df,
            ["filename", "audio_path", "audio", "file"],
            default=labels_df.columns[0],
        )
        patient_column = self._find_column(
            labels_df,
            ["NHC ID HSP", "nhc_id_hsp", "patient_id"],
        )
        label_column = self._find_column(
            labels_df,
            ["DX_Pilar", "dx_pilar", "diagnosis", "label"],
        )

        labels_df = labels_df.rename(
            columns={
                filename_column: "filename",
                patient_column: "patient_id",
                label_column: "diagnosis",
            }
        )

        labels_df["filename"] = labels_df["filename"].astype(str).str.strip()
        labels_df["patient_id"] = labels_df["patient_id"].astype(str).str.strip()
        labels_df["diagnosis"] = labels_df["diagnosis"].astype(str).str.strip()

        labels_df = labels_df[
            labels_df["diagnosis"].isin(self.label_map.keys())
            & labels_df["filename"].ne("")
            & labels_df["filename"].ne("nan")
            & labels_df["patient_id"].ne("")
            & labels_df["patient_id"].ne("nan")
        ].reset_index(drop=True)

        if labels_df.empty:
            raise ValueError(
                "No valid rows remain after filtering the CSV to "
                f"{self.target_classes}."
            )

        # Detect patients with contradictory labels before splitting.
        labels_per_patient = labels_df.groupby("patient_id")["diagnosis"].nunique()
        contradictory_patients = labels_per_patient[labels_per_patient > 1]
        if not contradictory_patients.empty:
            raise ValueError(
                "Some patients have more than one diagnosis in the CSV: "
                f"{contradictory_patients.index.tolist()[:10]}"
            )

        return labels_df

    def create_patient_split(self, labels_df):
        """Create a deterministic, approximately stratified patient split."""
        patient_labels = labels_df.groupby("patient_id")["diagnosis"].first()

        patient_to_fold = {}
        rng = np.random.default_rng(self.random_seed)

        for diagnosis in self.target_classes:
            class_patients = patient_labels[
                patient_labels == diagnosis
            ].index.to_numpy(copy=True)

            rng.shuffle(class_patients)

            for index, patient_id in enumerate(class_patients):
                patient_to_fold[patient_id] = index % self.num_folds

        if self.fold is not None:
            if not 0 <= int(self.fold) < self.num_folds:
                raise ValueError(
                    f"fold must be between 0 and {self.num_folds - 1}."
                )

            validation_fold = int(self.fold)

            if self.split == "train":
                selected_patients = {
                    patient_id
                    for patient_id, patient_fold in patient_to_fold.items()
                    if patient_fold != validation_fold
                }
            else:
                selected_patients = {
                    patient_id
                    for patient_id, patient_fold in patient_to_fold.items()
                    if patient_fold == validation_fold
                }
        else:
            # Backward-compatible deterministic 80/20 split based on folds.
            train_fold_limit = max(1, int(self.num_folds * 0.8))

            train_patients = {
                patient_id
                for patient_id, patient_fold in patient_to_fold.items()
                if patient_fold < train_fold_limit
            }
            validation_patients = set(patient_to_fold) - train_patients

            selected_patients = (
                train_patients if self.split == "train" else validation_patients
            )

        split_df = labels_df[
            labels_df["patient_id"].isin(selected_patients)
        ].reset_index(drop=True)

        if split_df.empty:
            logger.warning(
                "The %s split contains no recordings. This can happen when a "
                "class has fewer patients than num_folds.",
                self.split,
            )

        return split_df

    def build_segments(self):
        """Precompute every complete overlapping window from every recording."""
        segments = []
        missing_files = 0
        short_files = 0

        for _, row in self.df.iterrows():
            audio_path = os.path.join(self.audio_dir, row["filename"])

            if not os.path.exists(audio_path):
                missing_files += 1
                logger.warning("Audio file not found: %s", audio_path)
                continue

            try:
                duration = self.get_audio_duration(audio_path)
            except Exception as error:
                logger.error("Could not inspect %s: %s", audio_path, error)
                continue

            if duration < self.window_secs:
                short_files += 1
                logger.warning(
                    "Skipping %.2f-second file because the window is %.2f "
                    "seconds: %s",
                    duration,
                    self.window_secs,
                    audio_path,
                )
                continue

            start_sec = 0.0

            # A small tolerance avoids losing a valid final window because of
            # floating-point representation.
            while start_sec + self.window_secs <= duration + 1e-8:
                segments.append(
                    {
                        "audio_path": audio_path,
                        "filename": row["filename"],
                        "patient_id": row["patient_id"],
                        "start_sec": start_sec,
                        "label": self.label_map[row["diagnosis"]],
                    }
                )
                start_sec += self.stride_secs

        if missing_files:
            logger.warning("Missing audio files: %d", missing_files)
        if short_files:
            logger.warning("Recordings shorter than one window: %d", short_files)

        return segments

    @staticmethod
    def get_audio_duration(audio_path):
        """Read duration without loading the complete waveform when possible."""
        try:
            info = torchaudio.info(audio_path)
            if info.sample_rate <= 0:
                raise RuntimeError("Invalid sample rate returned by torchaudio.info")
            return info.num_frames / info.sample_rate
        except (AttributeError, RuntimeError, OSError):
            return librosa.get_duration(path=audio_path)

    # -----------------------------------------------------------------
    # Class statistics
    # -----------------------------------------------------------------

    def compute_class_counts(self):
        """Return segment counts as ``{class_id: number_of_segments}``."""
        class_counts = {
            class_id: 0 for class_id in range(self.num_classes)
        }

        for segment in self.segments:
            class_counts[segment["label"]] += 1

        return class_counts

    def get_classes_weights(self):
        """Return inverse segment-frequency weights for CrossEntropyLoss."""
        total_segments = len(self.segments)
        weights = []

        for class_id in range(self.num_classes):
            class_count = self.class_counts[class_id]

            if class_count == 0 or total_segments == 0:
                weight = 0.0
                logger.warning(
                    "Class %d (%s) has no segments in the %s split.",
                    class_id,
                    self.label_names[class_id],
                    self.split,
                )
            else:
                class_frequency = class_count / total_segments
                weight = 1.0 / class_frequency

            weights.append(weight)
            logger.info(
                "Class_id %d (%s) weight: %.6f",
                class_id,
                self.label_names[class_id],
                weight,
            )

        return weights

    # -----------------------------------------------------------------
    # Augmentation and models
    # -----------------------------------------------------------------

    def init_data_augmentator(self):
        """Initialize the project's waveform augmentator."""
        if DataAugmentator is None:
            raise ImportError(
                "augmentation_prob is greater than zero, but augmentation.py "
                "could not be imported."
            )

        self.data_augmentator = DataAugmentator(
            self.parameters.augmentation_noises_directory,
            self.parameters.augmentation_noises_labels_path,
            self.parameters.augmentation_rirs_directory,
            self.parameters.augmentation_rirs_labels_path,
            self.parameters.augmentation_window_size_secs,
            self.parameters.augmentation_effects,
        )

    def init_whisper_model(self):
        """Load Whisper for cache misses.

        Cached transcriptions can still be used when Whisper is unavailable.
        An error is raised only if a requested segment has no cached text.
        """
        if self.whisper_model is not None:
            return

        if not self.whisper_model_name:
            logger.info("Whisper loading disabled; transcription cache only.")
            return

        if whisper is None:
            logger.warning(
                "The whisper package is unavailable. Existing cached "
                "transcriptions can be read, but cache misses will fail."
            )
            return

        try:
            logger.info(
                "Loading Whisper model %s on %s",
                self.whisper_model_name,
                self.whisper_device,
            )
            self.whisper_model = whisper.load_model(
                self.whisper_model_name,
                device=self.whisper_device,
            )
        except Exception as error:
            logger.warning(
                "Whisper could not be loaded: %s. Existing cached "
                "transcriptions can still be used.",
                error,
            )

    def release_whisper_model(self):
        """Release Whisper and return its cached CUDA memory to the allocator."""
        if self.whisper_model is None:
            return

        whisper_was_on_cuda = self.whisper_device.type == "cuda"
        self.whisper_model = None

        if whisper_was_on_cuda:
            torch.cuda.empty_cache()
            logger.info("Released Whisper model from CUDA memory.")

    def init_text_feature_extractor_tokenizer(self):
        """Initialize the tokenizer selected in the project parameters."""
        if self.tokenizer is not None:
            return

        extractor = self.parameters.text_feature_extractor

        if extractor == "BERT_BASE_UNCASED":
            model_name = "bert-base-uncased"
        elif extractor == "BERT_BASE_CASED":
            model_name = "bert-base-cased"
        elif extractor == "BERT_LARGE_UNCASED":
            model_name = "bert-large-uncased"
        elif extractor == "BERT_LARGE_CASED":
            model_name = "bert-large-cased"
        elif extractor == "ROBERTA_LARGE":
            model_name = "roberta-large"
        elif extractor == "MODERN_BERT_BASE":
            model_name = "answerdotai/ModernBERT-base"
        elif extractor == "MODERN_BERT_LARGE":
            model_name = "answerdotai/ModernBERT-large"
        else:
            raise ValueError(
                "No valid text_feature_extractor choice was found: "
                f"{extractor}"
            )

        self.tokenizer = torch.hub.load(
            "huggingface/pytorch-transformers",
            "tokenizer",
            model_name,
        )

    # -----------------------------------------------------------------
    # Waveform processing
    # -----------------------------------------------------------------

    def load_audio_segment(self, audio_path, start_sec):
        """Load one segment, convert to mono, and resample in one operation."""
        waveform, _ = librosa.load(
            audio_path,
            sr=self.parameters.sample_rate,
            mono=True,
            offset=float(start_sec),
            duration=self.window_secs,
        )

        waveform = torch.from_numpy(waveform).float()
        waveform = self.ensure_fixed_length(waveform)

        return waveform

    def pad_waveform(self, waveform, target_samples):
        """Pad a short decoded segment using the configured padding strategy."""
        padding_type = getattr(self.parameters, "padding_type", "zero_pad")

        if waveform.numel() == 0:
            return torch.zeros(target_samples, dtype=torch.float32)

        if padding_type == "zero_pad":
            missing_samples = max(0, target_samples - waveform.shape[-1])
            return torch.nn.functional.pad(
                waveform,
                (0, missing_samples),
                mode="constant",
            )

        if padding_type == "repetition_pad":
            necessary_repetitions = int(
                np.ceil(target_samples / waveform.size(-1))
            )
            return waveform.repeat(necessary_repetitions)

        raise ValueError(
            f"Unknown padding_type {padding_type!r}. "
            "Use 'zero_pad' or 'repetition_pad'."
        )

    def ensure_fixed_length(self, waveform):
        """Ensure every returned waveform contains exactly one full window."""
        if waveform.size(-1) < self.window_samples:
            waveform = self.pad_waveform(waveform, self.window_samples)

        return waveform[: self.window_samples]

    def process_waveform(self, waveform):
        """Optionally augment a training segment while preserving its length."""
        should_augment = (
            self.split == "train"
            and self.augmentation_prob > 0
            and random.random() < self.augmentation_prob
        )

        if should_augment:
            waveform = self.data_augmentator(
                waveform,
                self.parameters.sample_rate,
            )

        waveform = waveform.squeeze()

        if waveform.dim() > 1:
            waveform = torch.mean(waveform, dim=0)

        return self.ensure_fixed_length(waveform)

    # -----------------------------------------------------------------
    # Transcription processing
    # -----------------------------------------------------------------

    def get_transcription_cache_path(self, audio_path, start_sec):
        """Return the text-cache path for one audio segment."""
        audio_stem = os.path.splitext(os.path.basename(audio_path))[0]
        cache_filename = f"{audio_stem}_{start_sec:.2f}.txt"
        return os.path.join(self.transcription_cache_dir, cache_filename)

    @staticmethod
    def _to_json_value(value):
        """Convert Whisper/NumPy values into JSON-serializable Python values."""
        if isinstance(value, dict):
            return {
                str(key): ADDataset._to_json_value(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [ADDataset._to_json_value(item) for item in value]
        if isinstance(value, np.generic):
            return value.item()
        if torch.is_tensor(value):
            return value.detach().cpu().tolist()
        return value

    def build_transcription_metadata(self, result, start_sec):
        """Build a sidecar payload with relative and recording-level timing."""
        window_start = float(start_sec)
        segments = self._to_json_value(result.get("segments", []))
        words = []

        for segment in segments:
            for whisper_word in segment.get("words", []) or []:
                word = dict(whisper_word)
                relative_start = float(word.get("start", 0.0))
                relative_end = float(word.get("end", relative_start))
                probability = word.pop("probability", None)

                word["start"] = relative_start
                word["end"] = relative_end
                word["absolute_start"] = window_start + relative_start
                word["absolute_end"] = window_start + relative_end
                if probability is not None:
                    word["confidence"] = float(probability)
                words.append(word)

        return {
            "text": result.get("text", "").strip(),
            "window_start": window_start,
            "window_duration": float(self.window_secs),
            "whisper_model": self.whisper_model_name,
            "language": result.get("language", self.whisper_language),
            "requested_language": self.whisper_language,
            "words": words,
            # Keep Whisper's segment records as well: these contain segment
            # timestamps, token IDs, average log probability, compression
            # ratio, no-speech probability, temperature, and word records.
            "segments": segments,
        }

    @staticmethod
    def _atomic_write(path, write_callback, mode="w", encoding="utf-8"):
        """Write one cache artifact without exposing a partial file."""
        cache_directory = os.path.dirname(path)
        os.makedirs(cache_directory, exist_ok=True)

        temporary_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode=mode,
                encoding=encoding,
                dir=cache_directory,
                prefix=os.path.basename(path) + ".",
                suffix=".tmp",
                delete=False,
            ) as cache_file:
                write_callback(cache_file)
                temporary_path = cache_file.name

            os.replace(temporary_path, path)
            temporary_path = None
        finally:
            if temporary_path is not None:
                try:
                    os.unlink(temporary_path)
                except FileNotFoundError:
                    pass

    def get_transcription(self, audio_path, start_sec, waveform, retain_model=False):
        """Read a cached transcription or transcribe the segment with Whisper."""
        cache_path = self.get_transcription_cache_path(audio_path, start_sec)

        if os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as transcription_file:
                return transcription_file.read().strip()

        self.init_whisper_model()

        if self.whisper_model is None:
            raise RuntimeError(
                "No cached transcription exists for this segment and Whisper "
                f"is unavailable: {cache_path}"
            )

        audio_16k = waveform

        if self.parameters.sample_rate != 16000:
            audio_16k = torchaudio.functional.resample(
                waveform=waveform,
                orig_freq=self.parameters.sample_rate,
                new_freq=16000,
            )

        try:
            result = self.whisper_model.transcribe(
                audio_16k.cpu().numpy(),
                fp16=self.whisper_device.type == "cuda",
                language=self.whisper_language,
                word_timestamps=True,
            )
        finally:
            # A cache miss can load Whisper lazily while the classifier is
            # training. Do not retain that model on the GPU afterward.
            if not retain_model:
                self.release_whisper_model()
        transcription = result.get("text", "").strip()
        metadata = self.build_transcription_metadata(result, start_sec)
        metadata_path = os.path.splitext(cache_path)[0] + ".json"

        # Publish both artifacts atomically so concurrent DataLoader workers
        # never expose a partially written text or JSON file.
        self._atomic_write(
            cache_path,
            lambda transcription_file: transcription_file.write(transcription),
        )
        self._atomic_write(
            metadata_path,
            lambda metadata_file: json.dump(
                metadata,
                metadata_file,
                ensure_ascii=False,
                indent=2,
            ),
        )

        return transcription

    def get_transcription_tokens(self, transcription):
        """Convert one segment transcription to token IDs."""
        self.init_text_feature_extractor_tokenizer()

        indexed_tokens = self.tokenizer.encode(
            transcription,
            add_special_tokens=True,
        )
        transcription_tokens = torch.tensor(indexed_tokens, dtype=torch.long)

        if len(transcription_tokens) > self.tokenizer.model_max_length:
            logger.info(
                "Transcription has %d tokens and will be truncated to %d.",
                len(transcription_tokens),
                self.tokenizer.model_max_length,
            )
            transcription_tokens = transcription_tokens[
                : self.tokenizer.model_max_length
            ]

        return transcription_tokens

    # -----------------------------------------------------------------
    # Mandatory torch Dataset methods
    # -----------------------------------------------------------------

    def __getitem__(self, index):
        """Return one overlapping audio window and its text/label data."""
        segment = self.segments[index]

        audio_path = segment["audio_path"]
        start_sec = segment["start_sec"]
        label = segment["label"]

        # Transcribe the clean waveform. Augmentation is applied only to the
        # waveform returned to the model, not to the cached transcription.
        clean_waveform = self.load_audio_segment(audio_path, start_sec)
        transcription = self.get_transcription(
            audio_path,
            start_sec,
            clean_waveform,
        )
        transcription_tokens = self.get_transcription_tokens(transcription)

        waveform = self.process_waveform(clean_waveform)
        label_tensor = torch.tensor(label, dtype=torch.long)

        return waveform, label_tensor, transcription_tokens

    def __len__(self):
        return self.num_files

    # -----------------------------------------------------------------
    # Optional DataLoader helper
    # -----------------------------------------------------------------

    def collate_fn(self, batch):
        """Stack fixed waveforms and pad variable-length token sequences.

        Use this method as ``collate_fn=dataset.collate_fn`` when constructing
        a DataLoader. It returns the same three logical objects as __getitem__:
        batched waveforms, labels, and padded transcription tokens.
        """
        waveforms, labels, transcription_tokens = zip(*batch)

        waveforms = torch.stack(waveforms)
        labels = torch.stack(labels)

        padding_value = self.tokenizer.pad_token_id
        if padding_value is None:
            padding_value = 0

        transcription_tokens = pad_sequence(
            transcription_tokens,
            batch_first=True,
            padding_value=padding_value,
        )

        return waveforms, labels, transcription_tokens

class SimpleADDataset(ADDataset):
    """
    A simplified version of ADDataset that, instead of using an sliding window,
    It uses only one desired part of the audio file.

    Accepts the same constructor arguments as ADDataset and reuses its
    patient split, preprocessing, transcription, collation and class weights.
    Each valid recording has exactly one dataset index, regardless of length.
    With a sampler that visits each index once (e.g. DataLoader with
    shuffle=True), every recording contributes one sample per epoch.

    Training samples from a fixed pool of evenly spaced crops, using
    PyTorch's worker-seeded RNG. Evaluation always uses the center crop.
    Transcription cost is bounded by the pool size, independently of epochs.
    Short recordings are padded using the configured padding strategy.
    stride_secs is retained for constructor compatibility but does not
    control crop selection. The return value remains
    ``waveform, label, transcription_tokens``.
    """

    def build_segments(self)->list[dict]:
        """Index recordings once instead of expanding overlapping windows."""
        recordings = []
        seen_paths = set()
        self.crops_per_recording = int(
            getattr(self.parameters, "crops_per_recording", 8)
        )
        if self.crops_per_recording < 1:
            raise ValueError("crops_per_recording must be at least 1.")

        if self.window_samples < 1:
            raise ValueError("window_secs must span at least one audio sample.")

        for _, row in self.df.iterrows():
            audio_path = os.path.realpath(
                os.path.join(self.audio_dir, row["filename"])
            )
            if audio_path in seen_paths:
                continue
            seen_paths.add(audio_path)

            if not os.path.isfile(audio_path):
                logger.warning("Audio file not found: %s", audio_path)
                continue

            try:
                duration = self.get_audio_duration(audio_path)
                if not np.isfinite(duration) or duration <= 0:
                    raise ValueError("Recording duration must be finite and positive.")
            except Exception as error:
                logger.error("Could not inspect %s: %s", audio_path, error)
                continue

            max_start_sample = max(
                0,
                int(np.floor(duration * self.parameters.sample_rate))
                - self.window_samples,
            )
            if self.split != "train" or self.crops_per_recording == 1:
                crop_starts = [max_start_sample // 2]
            else:
                crop_starts = sorted({
                    index * max_start_sample // (self.crops_per_recording - 1)
                    for index in range(self.crops_per_recording)
                })

            recordings.append(
                {
                    "audio_path": audio_path,
                    "filename": row["filename"],
                    "patient_id": row["patient_id"],
                    "duration": duration,
                    "crop_starts": crop_starts,
                    "label": self.label_map[row["diagnosis"]],
                }
            )

        # The parent's length, counts and weights now operate on recordings.
        return recordings

    def prepare_transcriptions(self):
        """Fill the finite crop cache before training, retaining one ASR model.

        Existing transcripts are reused, so an interrupted pass can resume.
        Run in the parent process before constructing the classifier/workers.
        """
        original_device = self.whisper_device
        self.whisper_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        total = sum(len(recording["crop_starts"]) for recording in self.segments)
        logger.info("[%s] Preparing transcripts for %d fixed crops", self.split, total)
        prepared = 0
        try:
            for recording in self.segments:
                for start_sample in recording["crop_starts"]:
                    start_sec = start_sample / self.parameters.sample_rate
                    audio_path = recording["audio_path"]
                    cache_path = self.get_transcription_cache_path(audio_path, start_sec)
                    if not os.path.exists(cache_path):
                        waveform = self.load_audio_segment(audio_path, start_sec)
                        self.get_transcription(
                            audio_path, start_sec, waveform, retain_model=True
                        )
                    prepared += 1
                    if prepared % 25 == 0 or prepared == total:
                        logger.info("[%s] Transcripts ready: %d/%d", self.split, prepared, total)
        finally:
            self.release_whisper_model()
            self.whisper_device = original_device

    def get_transcription_cache_path(self, audio_path, start_sec):
        """Keep cached crops distinct down to their sample offsets.

        Include the recording path and transcription settings to avoid
        collisions with other recordings or the sliding-window text cache.
        """
        cache_identity = json.dumps(
            [
                os.path.realpath(audio_path),
                self.parameters.sample_rate,
                self.window_secs,
                self.whisper_model_name,
                self.whisper_language,
            ],
            ensure_ascii=False,
        )
        recording_key = hashlib.sha256(cache_identity.encode("utf-8")).hexdigest()
        start_sample = int(round(start_sec * self.parameters.sample_rate))
        return os.path.join(
            self.transcription_cache_dir,
            f"simple_{recording_key}_{start_sample}.txt",
        )

    def __getitem__(self, index):
        """Return one fixed-length crop and the transcription of that crop."""
        recording = self.segments[index]
        crop_starts = recording["crop_starts"]
        if self.split == "train" and len(crop_starts) > 1:
            start_sample = crop_starts[int(torch.randint(len(crop_starts), ()).item())]
        else:
            start_sample = crop_starts[0]
        start_sec = start_sample / self.parameters.sample_rate

        clean_waveform = self.load_audio_segment(recording["audio_path"], start_sec)
        transcription = self.get_transcription(
            recording["audio_path"], start_sec, clean_waveform
        )
        transcription_tokens = self.get_transcription_tokens(transcription)
        waveform = self.process_waveform(clean_waveform)
        label_tensor = torch.tensor(recording["label"], dtype=torch.long)

        return waveform, label_tensor, transcription_tokens


class PrecomputedADDataset(ADDataset):
    """Load paired recording features produced by ``utils/prepro_embeddings.py``.

    Whisper's ``preprocessing/transcriptions.csv`` and ``words/*.csv`` are
    consumed during embedding preprocessing; they are not needed again here.
    Labels and patient folds come from the same CSV as the raw-audio datasets.
    One item is ``(speech_features, label, text_features, speech_mask, text_mask)``, where features are
    float32 tensors of shape ``[tokens, channels]``. No audio, tokenizer,
    Whisper, waveform augmentation, or feature encoder is loaded.

    ``embeddings_dir`` defaults to ``parameters.precomputed_features_dir``.
    The default suffixes match DistilBERT + wav2vec2 preprocessing:
    ``<uid>distil.pt`` and ``<uid>distil_audio.pt``. Override them using
    ``precomputed_text_suffix`` and ``precomputed_audio_suffix`` (including
    ``.pt``), e.g. ``distil_pauses.pt`` / ``distil_pauses_mel.pt``.
    The UID is the basename of the label CSV's filename without its extension.

    Each feature file requires a boolean mask saved at ``<feature_stem>_mask.pt``.
    Text masks retain real special tokens; audio masks retain aligned tokens
    and the global summary at position zero. Padding is excluded from attention
    and pooling. Legacy features need masks from utils/backfill_embedding_masks.py.
    Missing pairs fail explicitly rather than silently changing the cohort.
    Recordings may have different token counts; batches pad to their longest
    recording and mark all additional positions invalid in both masks.
    """

    def __init__(
        self, input_parameters, embeddings_dir=None, split="train", fold=None,
        num_folds=5, target_classes=None, ignore_labels=None,
    ):
        # Deliberately do not call ADDataset.__init__: its raw-audio setup is
        # still available unchanged, but is unnecessary for saved features.
        self.parameters = copy.deepcopy(input_parameters)
        self.split = split.lower()
        if self.split not in {"train", "val", "validation", "test"}:
            raise ValueError("split must be 'train', 'val', 'validation', or 'test'.")
        self.labels_path = (
            self.parameters.train_labels_path if self.split == "train"
            else self.parameters.validation_labels_path
        )
        self.fold = fold
        self.num_folds = int(getattr(self.parameters, "num_folds", num_folds))
        self.random_seed = int(getattr(self.parameters, "random_seed", 1234))
        if self.num_folds < 2:
            raise ValueError("num_folds must be at least 2.")
        self.target_classes = [
            label for label in (
                ["lvPPA", "nfPPA", "svPPA"] if target_classes is None else target_classes
            ) if label not in (ignore_labels or [])
        ]
        self.label_map = {label: index for index, label in enumerate(self.target_classes)}
        self.label_names = list(self.target_classes)
        self.num_classes = len(self.label_map)
        if not self.num_classes:
            raise ValueError("No target classes remain after applying ignore_labels.")
        self.embeddings_dir = embeddings_dir or getattr(
            self.parameters, "precomputed_features_dir", None
        )
        if not self.embeddings_dir or not os.path.isdir(self.embeddings_dir):
            raise FileNotFoundError(f"Embedding directory not found: {self.embeddings_dir}")
        self.text_suffix = getattr(self.parameters, "precomputed_text_suffix", "distil.pt")
        self.audio_suffix = getattr(self.parameters, "precomputed_audio_suffix", "distil_audio.pt")
        for suffix in (self.text_suffix, self.audio_suffix):
            if not suffix or os.path.basename(suffix) != suffix or not suffix.endswith(".pt"):
                raise ValueError("Feature suffixes must be filenames ending in .pt.")
        if self.text_suffix == self.audio_suffix:
            raise ValueError("Audio and text feature suffixes must differ.")
        self.whisper_model = None  # Supports the trainer's release hook.
        self.tokenizer = None
        self.augmentation_prob = 0.0
        self.df = self.create_patient_split(self.load_and_prepare_csv())
        self.segments = self.build_segments()
        self.num_files = len(self.segments)
        self.class_counts = self.compute_class_counts()
        self.feature_shapes = None
        if self.num_files:
            speech, _, text, _, _ = self[0]
            self.feature_shapes = (speech.shape, text.shape)
        logger.info(
            "[%s] Loaded %d precomputed recording pairs: %s",
            self.split, self.num_files, self.class_counts,
        )

    def build_segments(self):
        """Index saved pairs after assigning folds over the complete label CSV."""
        recordings = []
        seen_uids = {}
        # Check UID collisions before splitting so different patients cannot
        # accidentally share the same feature files across train/validation.
        for _, row in self.load_and_prepare_csv().iterrows():
            uid = os.path.splitext(os.path.basename(row["filename"]))[0]
            identity = (row["filename"], row["patient_id"], row["diagnosis"])
            if uid in seen_uids and seen_uids[uid] != identity:
                raise ValueError(f"Multiple recordings map to feature UID {uid!r}.")
            seen_uids[uid] = identity

        for _, row in self.df.drop_duplicates("filename").iterrows():
            uid = os.path.splitext(os.path.basename(row["filename"]))[0]
            speech_path = self._feature_path(row, self.audio_suffix)
            text_path = self._feature_path(row, self.text_suffix)
            speech_mask_path = os.path.splitext(speech_path)[0] + "_mask.pt"
            text_mask_path = os.path.splitext(text_path)[0] + "_mask.pt"
            for path in (speech_path, text_path):
                if not os.path.isfile(path):
                    raise FileNotFoundError(f"Missing precomputed feature file: {path}")
            for path in (speech_mask_path, text_mask_path):
                if not os.path.isfile(path):
                    raise FileNotFoundError(
                        f"Missing precomputed mask: {path}. Reconstruct legacy masks with "
                        "python -m utils.backfill_embedding_masks (see README)."
                    )
            recordings.append({
                "filename": row["filename"], "patient_id": row["patient_id"],
                "uid": uid, "speech_path": speech_path, "text_path": text_path,
                "speech_mask_path": speech_mask_path, "text_mask_path": text_mask_path,
                "label": self._recording_label(row),
            })
        return recordings

    def _feature_path(self, row, suffix):
        uid = os.path.splitext(os.path.basename(row["filename"]))[0]
        return os.path.join(self.embeddings_dir, uid + suffix)

    def _recording_label(self, row):
        return self.label_map[row["diagnosis"]]

    @staticmethod
    def _load_features(path):
        features = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(features, torch.Tensor):
            raise ValueError(f"Expected a feature tensor: {path}")
        if features.ndim != 2 or min(features.shape) < 1 or not features.is_floating_point():
            raise ValueError(f"Expected a nonempty floating [tokens, channels] tensor: {path}")
        features = features.detach().to(dtype=torch.float32)
        if not torch.isfinite(features).all():
            raise ValueError(f"Non-finite precomputed features: {path}")
        return features

    def __getitem__(self, index):
        recording = self.segments[index]
        speech = self._load_features(recording["speech_path"])
        text = self._load_features(recording["text_path"])
        if speech.shape[0] != text.shape[0]:
            raise ValueError(f"Audio/text token counts differ for {recording['uid']}.")
        if self.feature_shapes is not None and (speech.shape[1], text.shape[1]) != tuple(
                shape[1] for shape in self.feature_shapes):
            raise ValueError(f"Inconsistent precomputed feature dimensions for {recording['uid']}.")
        speech_mask = self._load_mask(recording["speech_mask_path"], speech.shape[0])
        text_mask = self._load_mask(recording["text_mask_path"], text.shape[0])
        return speech, torch.tensor(recording["label"], dtype=torch.long), text, speech_mask, text_mask

    @staticmethod
    def _load_mask(path, length):
        mask = torch.load(path, map_location="cpu", weights_only=True)
        if (not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool
                or mask.shape != (length,) or not mask.any()):
            raise ValueError(f"Expected a nonempty boolean mask of shape [{length}]: {path}")
        return mask

    @staticmethod
    def collate_fn(batch):
        """The fourth batch tensor holds masks in [batch, audio/text, tokens] order."""
        speech, labels, text, speech_masks, text_masks = zip(*batch)
        speech, text = pad_sequence(speech, batch_first=True), pad_sequence(text, batch_first=True)
        masks = torch.stack((
            pad_sequence(speech_masks, batch_first=True, padding_value=False),
            pad_sequence(text_masks, batch_first=True, padding_value=False),
        ), dim=1)
        return speech, torch.stack(labels), text, masks


class PrecomputedADReSSoDataset(PrecomputedADDataset):
    """Reuse paired tensor loading with explicit ADReSSo recording partitions.

    Training/validation use saved NPY development folds. ``test`` loads every
    official test recording without folding and returns label -1 (unlabeled).
    Test batches are for inference, never loss or diagnostic metric calculation.
    """

    def __init__(self, input_parameters, embeddings_dir=None, split="train", fold=None):
        self.index = ADReSSoIndex(getattr(input_parameters, "dataset_root", None))
        if split.lower() == "test":
            embeddings_dir = embeddings_dir or getattr(input_parameters, "precomputed_test_features_dir", None)
            embeddings_dir = embeddings_dir or str(self.index.root / "test-dist" / "text")
        super().__init__(input_parameters, embeddings_dir=embeddings_dir, split=split,
                         fold=fold, target_classes=list(ADRESSO_LABELS))

    def load_and_prepare_csv(self):
        records = self.index.test if self.split == "test" else self.index.training
        return pd.DataFrame(records)

    def create_patient_split(self, labels_df):
        return pd.DataFrame(self.index.select(self.split, self.fold, self.num_folds))

    def _feature_path(self, row, suffix):
        name = row["uid"] + suffix
        candidates = [Path(self.embeddings_dir) / name]
        if self.split != "test":
            candidates.append(Path(self.embeddings_dir) / row["diagnosis"] / name)
        existing = [p for p in candidates if p.is_file()]
        if len(existing) > 1:
            raise ValueError(f"Ambiguous ADReSSo feature files: {existing}")
        return str(existing[0] if existing else candidates[0])

    def _recording_label(self, row):
        return UNLABELED if self.split == "test" else super()._recording_label(row)

    def compute_class_counts(self):
        if self.split == "test":
            return {class_id: 0 for class_id in self.label_map.values()}
        return super().compute_class_counts()

    def get_classes_weights(self):
        if self.split == "test":
            raise ValueError("Unlabeled ADReSSo test recordings cannot supply class weights")
        return super().get_classes_weights()


def make_precomputed_dataset(parameters, **kwargs):
    dataset = getattr(parameters, "dataset", "ppa")
    if dataset == "adresso":
        if getattr(parameters, "word_handcrafted_features_dir", None):
            return WordHandcraftedADReSSoDataset(parameters, **kwargs)
        return PrecomputedADReSSoDataset(parameters, **kwargs)
    if dataset == "ppa":
        return PrecomputedADDataset(parameters, **kwargs)
    raise ValueError(f"Unknown dataset: {dataset}")


class WordHandcraftedADReSSoDataset(PrecomputedADReSSoDataset):
    """ADReSSo word embeddings plus per-word handcrafted acoustic features.

    Enabled with ``--word_handcrafted_features_dir`` (default None keeps
    PrecomputedADReSSoDataset unchanged). The directory comes from
    ``utils/extract_word_handcrafted_features.py`` and holds, per recording,
    ``<uid>_word_handcrafted.pt`` [words, features] in the same word order as
    the embeddings, plus ``<uid>_word_handcrafted_mask.pt`` and
    ``metadata.json`` (feature names).

    The features are appended to the audio embedding of each word, so the
    model receives [words, audio_dims + features] audio tensors and needs no
    architecture change; their columns can be attributed one by one.

    Preprocessing: ``log1p`` on the heavy-tailed time features (duration and
    pauses, which reach tens of seconds), then z-score with the mean/std of
    the *training recordings of the same fold* (no validation statistics leak
    into training). Words without valid handcrafted features get all zeros,
    i.e. the training mean.
    """

    LOG_FEATURES = ("duration", "pause_before", "pause_after")
    SUFFIX = "_word_handcrafted.pt"

    def __init__(self, input_parameters, embeddings_dir=None, split="train", fold=None):
        self.handcrafted_dir = input_parameters.word_handcrafted_features_dir
        metadata_path = os.path.join(self.handcrafted_dir, "metadata.json")
        if not os.path.isfile(metadata_path):
            raise FileNotFoundError(f"Missing handcrafted metadata: {metadata_path}")
        with open(metadata_path) as handle:
            self.handcrafted_names = list(json.load(handle)["feature_names"])
        self.log_columns = [i for i, name in enumerate(self.handcrafted_names) if name in self.LOG_FEATURES]
        self.handcrafted_mean = self.handcrafted_std = None
        super().__init__(input_parameters, embeddings_dir=embeddings_dir, split=split, fold=fold)
        # The parent checks every loaded tensor against feature_shapes, so it keeps
        # seeing the embedding-only shapes; feature_shapes exposes the widened ones.
        self.embedding_shapes = self.feature_shapes
        self.handcrafted_mean, self.handcrafted_std = self.training_statistics()
        if self.num_files:
            speech, _, text, _, _ = self[0]
            self.feature_shapes = (speech.shape, text.shape)

    def load_handcrafted(self, uid, words):
        features_dir = self.handcrafted_dir
        if self.split == "test":
            features_dir = getattr(self.parameters, "word_handcrafted_test_features_dir", None) or features_dir
        features = torch.load(os.path.join(features_dir, uid + self.SUFFIX), map_location="cpu",
                              weights_only=True).to(torch.float32)
        mask = torch.load(os.path.join(features_dir, uid + "_word_handcrafted_mask.pt"),
                          map_location="cpu", weights_only=True).bool()
        if features.shape != (words, len(self.handcrafted_names)) or mask.shape != (words,):
            raise ValueError(f"Handcrafted features of {uid} do not match its {words} words.")
        features = features.clone()
        features[:, self.log_columns] = torch.log1p(features[:, self.log_columns].clamp_min(0))
        return features, mask

    def training_statistics(self):
        """Mean/std over valid words of the training recordings of this fold."""
        records = self.index.select("train", self.fold, self.num_folds) if self.fold is not None \
            else self.index.training
        rows = []
        for record in records:
            features = torch.load(os.path.join(self.handcrafted_dir, record["uid"] + self.SUFFIX),
                                  map_location="cpu", weights_only=True).to(torch.float32)
            mask = torch.load(os.path.join(self.handcrafted_dir, record["uid"] + "_word_handcrafted_mask.pt"),
                              map_location="cpu", weights_only=True).bool()
            features[:, self.log_columns] = torch.log1p(features[:, self.log_columns].clamp_min(0))
            rows.append(features[mask])
        rows = torch.cat(rows)
        return rows.mean(0), rows.std(0).clamp_min(1e-6)

    def __getitem__(self, index):
        if self.handcrafted_mean is None:  # parent __init__ probing shapes before statistics exist
            return super().__getitem__(index)
        widened, self.feature_shapes = self.feature_shapes, self.embedding_shapes
        try:
            speech, label, text, speech_mask, text_mask, *rest = super().__getitem__(index)
        finally:
            self.feature_shapes = widened
        features, valid = self.load_handcrafted(self.segments[index]["uid"], speech.shape[0])
        features = (features - self.handcrafted_mean) / self.handcrafted_std
        features[~valid] = 0.0
        return (torch.cat((speech, features), dim=1), label, text, speech_mask, text_mask, *rest)
