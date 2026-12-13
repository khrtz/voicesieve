# voicesieve

A Python library that keeps only the parts of a recording spoken by one given person.

[日本語](README.md) ・ English

![license MIT](https://img.shields.io/badge/license-MIT-0a58ca?style=flat-square)
![python 3.10-3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-0a58ca?style=flat-square)
![typed](https://img.shields.io/badge/types-py.typed-8a8f98?style=flat-square)

![A synthetic conversation on a timeline: per-window similarity, the decision score and the kept segments](docs/images/hero.png)

<sub>The library run on synthetic data (sine tones as "voices", random 192-D vectors as embeddings). Top: ground truth. Middle: similarity of each 1.5 s window (grey dots) and the decision score after every step (blue line). Bottom: kept segments. Rebuild with `scripts/make_figures.py`.</sub>

---

Input: a waveform array (or a file) and samples of the person's voice. Output: a list of segments (start, end, similarity).
Typical uses: pulling your own turns out of a meeting recording, splitting an interview by speaker, collecting clean utterances of one voice.

> **Do not use other people's voices without permission.** Extracted speech can also be used to clone a voice (to train speech synthesis).
> Work only with recordings whose speakers agreed, and follow the laws on recording and on use, and the terms of any speech synthesis model you use.

## What it solves

| Approach | Returns | Problem |
| --- | --- | --- |
| Speaker diarization (e.g. pyannote.audio) | "who spoke when", with anonymous labels (SPEAKER_00, ...) | Which label is the person you want is a separate question |
| Speaker verification per window with a fixed threshold | "similar / not similar" per window | Microphone, room and music shift the whole recording's similarity. A similar-sounding partner scores like the target in a single window |
| **voicesieve** | Segments of the target (start, end, similarity) | See "Limitations" |

voicesieve starts from per-window speaker-verification similarity and then **corrects the decision with information from the same recording**:

- Windows that are certainly the target form "the target's voice in this recording"; its similarity is averaged with the profile similarity (cancels per-recording shifts).
- The voices in the recording are clustered, and target / not target is decided **per voice group**, not per window. (In real recordings with the original tool, the group means came out near 0.95 for the target and near 0.65 for a similar-sounding partner.)
- When there is enough of the other voices, a logistic regression re-draws the line between target and others inside the recording.
- Utterances where two people overlap are dropped by looking at the **lowest window** inside, not at the utterance as a whole.

The threshold is picked automatically at the point of fewest errors between the target and other-voice similarity distributions.

## Install

Not on PyPI. Install from GitHub:

```bash
pip install "voicesieve[models] @ git+https://github.com/khrtz/voicesieve"
```

| extra | Installs | For |
| --- | --- | --- |
| none | numpy, scipy, scikit-learn, soundfile | The decision logic only (bring your own embedder and VAD) |
| `[models]` | torch, speechbrain, silero-vad | Default embedder (ECAPA-TDNN) and VAD (Silero) |
| `[separate]` | torch, demucs | Removing music before matching |
| `[all]` | all of the above | |

Model weights are fetched on first use: ECAPA from Hugging Face `speechbrain/spkrec-ecapa-voxceleb` (stored in `~/.cache/voicesieve/`, no token needed); Silero VAD ships inside its pip package; Demucs `htdemucs_ft` goes to the torch hub cache (`~/.cache/torch/hub/checkpoints/`). A GPU is used if present; otherwise everything runs on the CPU.

## Usage

### Your own turns in a meeting

```python
from voicesieve import enroll, extract

# recordings where only you speak; about a minute in total is enough
profile = enroll(["me_01.wav", "me_02.wav"])
profile.save("me.json")              # later: Profile.load("me.json")

segments = extract("meeting.wav", None, profile)   # for arrays: extract(wav, sr, profile)
for s in segments:
    print(f"{s.start:8.2f} - {s.end:8.2f}  similarity {s.similarity:.3f}")
```

With samples of other voices, `enroll(samples, negatives=[...])` sets the threshold from both distributions.

### Clean utterances only

Instead of turns inside a conversation, keep whole utterances that contain only the target, and drop overlapped ones with a reason.

```python
from voicesieve import UtteranceConfig, extract_detailed

ex = extract_detailed("interview.wav", None, profile, UtteranceConfig())
for s in ex.segments:
    print("keep", round(s.start, 2), round(s.end, 2), round(s.similarity, 3), round(s.window_min, 3))
for s, reason in ex.rejected:
    print("drop", round(s.start, 2), round(s.end, 2), reason)
```

### No voice sample

`discover` returns the voices that talk the most, in the most recordings, as ranked candidates. Mixing recordings where the person talks alone with recordings where they talk with others makes their voice the only one common to all. **Listen before you use the result.**

```python
from voicesieve import discover

candidates = discover(["ep1.wav", "ep2.wav", "ep3.wav"])
profile = candidates[0].profile
print(candidates[0].n_recordings, candidates[0].share)
```

### Speech over music

Install `[separate]` and separate the voice first. The timeline is unchanged, so the segments apply to the original audio.

```python
import soundfile as sf
from voicesieve import extract
from voicesieve.separate import VocalSeparator

wav, sr = sf.read("show.wav")
vocals = VocalSeparator().vocals_mono(wav, sr, 16000)
segments = extract(vocals, 16000, profile)
```

### Another embedding model

Anything with `sample_rate`, `name` and `embed(clips)` works. The defaults (threshold 0.45 and so on) were set for ECAPA cosine similarity; measure thresholds again for another model.

```python
import numpy as np

class MyEmbedder:
    name = "my-model"
    sample_rate = 16000

    def embed(self, clips: list[np.ndarray]) -> np.ndarray:
        ...  # return (N, D) L2-normalised embeddings

emb = MyEmbedder()
profile = enroll(samples, embedder=emb)
segments = extract(wav, sr, profile, embedder=emb)
```

The VAD can be replaced with `vad=function(wav16k, sr) -> [(start, end), ...]`, or skipped by passing `regions=[...]`.

## API summary

| Name | What it does |
| --- | --- |
| `enroll(samples, sr=None, *, negatives=None, embedder=None, vad=None) -> Profile` | Profile from recordings of the target alone. The threshold is measured leave-one-out (against a voice built without the sample being scored) |
| `discover(recordings, sr=None, *, top=3, ...) -> list[Candidate]` | Voices that recur across recordings, ranked |
| `extract(audio, sr, profile, config=None, *, embedder=None, vad=None, regions=None) -> list[Segment]` | The segments |
| `extract_detailed(...) -> Extraction` | Also per-window similarity and score, voice groups, rejected utterances with reasons |
| `TurnConfig` | Turns inside conversations (default): windows, adaptation, groups, classifier, smoothing, segments |
| `UtteranceConfig` | Whole clean utterances: whole 0.45, lowest window 0.25, ... |
| `Segment` | `start`, `end` (with padding), `core_start`, `core_end`, `similarity`, `window_min` |
| `Profile` | `embedding`, `threshold`, `model`, `save()`, `load()` (JSON) |
| `Embedder` (Protocol), `EcapaEmbedder`, `SileroVAD` | Replaceable parts and the default implementations |
| `voicesieve.separate.VocalSeparator` | Demucs vocals (`[separate]`) |
| `voicesieve.scoring`, `voicesieve.threshold` | The individual steps (`anchor_adapt`, `group_adjust`, `discriminate`, `smooth_scores`, `suggest_threshold`) |

Every tuning value is a named default in `TurnConfig` / `UtteranceConfig`; each is documented in [`src/voicesieve/config.py`](src/voicesieve/config.py).

## How it works

![Pipeline: audio, optional vocal separation and speech regions, then two branches, TurnConfig and UtteranceConfig](docs/images/pipeline.png)

**TurnConfig (turns inside conversations)**

1. Speech regions (Silero VAD) are cut into 1.5 s windows (0.75 s hop); each window gets an ECAPA embedding.
2. If at least 20 windows have profile similarity >= threshold + 0.1 (certainly the target), their mean is "the target's voice in this recording", and the score is the mean of the two similarities.
3. Windows above threshold - 0.25 are clustered (average linkage, cosine distance 0.7). A group whose mean voice has similarity >= 0.75 to the profile is the target's. Windows in the target's group count as the target from threshold - 0.12; windows in another group only from threshold + 0.12. In regions up to 8 s, the windows take the majority group.
4. If the other groups have at least 150 windows (and 5 % of the grouped windows) and there are at least 50 certain target windows, a logistic regression is trained on the two and its probability becomes the score. Nothing happens for recordings with little of anyone else.
5. Scores are smoothed with the median of 2 windows on each side, inside the same speech region only.
6. Windows over the threshold are joined, gaps under 1 s filled, pieces under 1.5 s dropped, pieces over 120 s split at the quietest point of their second half, and 0.3 s of padding added.

**UtteranceConfig (clean utterances)**

1. Gaps under 0.3 s are joined; utterances over 15 s are split at energy valleys into 1.5-15 s pieces; 0.1 s of padding is added.
2. Each utterance gets an embedding of the whole and of its 1.5 s windows.
3. First pass: keep utterances with whole similarity >= 0.45 and lowest window >= 0.25.
4. The centroid of the top 50 % of those (weighted by length) plus the profile becomes the new centre.
5. Second pass: the same two checks plus a length of 1-20 s; every dropped utterance gets a reason.

**Automatic threshold**

![Score distributions of target and other voices, and the error rates per threshold](docs/images/threshold.png)

<sub>Synthetic data (random 192-D vectors). The threshold minimises missed target + accepted others; if the minimum is a range, its middle. The result is kept within 0.3-0.6.</sub>

With target samples only (no `negatives`), the threshold is the 10th percentile of the target scores minus 0.05, capped at 0.45 (a value other people rarely reached with ECAPA in the original tool).

## Measured numbers

All numbers come from the two private tools this library was cut out of. **They were not measured again after the code was moved into this library** (see "Limitations").

### Clean utterances (UtteranceConfig)

Conditions: a test recording of 3 voices made with a speech synthesis (TTS) model, with background music mixed in at 6 dB; Demucs vocals first; fixed random seed. Similarity is the cosine to the re-centred profile (ECAPA).

| Item | Value |
| --- | --- |
| Target utterances | 0.474-0.870 |
| Similar female voice | 0.005-0.386 |
| Male voice | 0.025-0.293 |
| Two people overlapping (whole utterance) | 0.131-0.621 |
| Two people overlapping (lowest window) | 0.079-0.193 |
| Recall in time (defaults: whole 0.45, window 0.25) | **0.901** |
| Precision in time (same) | **1.000** (nothing from others) |
| Precision in time without the window check | 0.925 |

![Measured similarity ranges, and precision with and without the lowest-window check](docs/images/measured.png)

Overlapped utterances reach 0.621 as a whole, above the 0.45 threshold. Their lowest window stays at or below 0.193, so the window check removes them. The margin between the target and the similar voice was only 0.088 (0.474 vs. 0.386).

### Turns inside conversations (TurnConfig)

Conditions: real conversation recordings (rules of thumb from the original tool's README; counts and other conditions were not recorded).

| Item | Value |
| --- | --- |
| Group mean voice vs. profile | target near 0.95, similar-sounding partner near 0.65 |
| Mean similarity per segment | target 0.5-0.7, others mostly below 0.35 |

### Embedding models

Conditions: AUC of the raw profile similarity (no adaptation) on hand-labelled windows (target vs. others). The test set is small and the values are unstable.

| Model | dev AUC | test AUC |
| --- | --- | --- |
| ECAPA-TDNN (SpeechBrain, VoxCeleb) | 0.961 | **0.711** |
| CAM++ | 0.948 | 0.511 |
| ResNet34 (WeSpeaker) | 0.740 | 0.533 |

![dev and test AUC per embedding model](docs/images/models.png)

ECAPA became the default from this comparison. In the same comparison, ECAPA with the in-recording adaptation had a test AUC of 0.733.

### Demucs vocal separation speed

| Item | Value |
| --- | --- |
| Vocals of 248 s of audio | 9.7 s (only the vocals model of the bag; author's GPU, RTX 3080 10 GB) |
| GPU memory (reserved) | 772 MB |
| Without a fixed seed | the same recording gave 84 utterances / 36 kept and 83 / 34 |
| With `random.seed(0)` | the utterance list matched exactly |

## Design decisions and what was dropped

- **1.5 s windows, 0.75 s hop.** Taken over from the original tool as is (no comparison with other lengths was recorded). Speech under 0.5 s is not scored.
- **Profile similarity alone was dropped.** Microphone and music differences pushed even the target down into the 0.4s. The score averages it with the similarity to the recording's own certain target windows.
- **Decide per voice group, not per window.** A similar-sounding partner overlaps the target window by window, but the mean of one person's windows is stable and clearly apart.
- **No classifier for solo recordings.** Learning a line from a few other-voice windows also cut away the target's own voice. It runs only with 150+ other-group windows (and 5 %+).
- **Smoothing stays inside a speech region.** Smoothing across regions erased the target's short replies between someone else's turns.
- **Overlapped utterances are dropped by the lowest window.** The whole-utterance similarity alone gave precision 0.925; adding the window check gave 1.000.
- **Thresholds are measured leave-one-out.** Scoring the samples a profile was built from is too optimistic.
- **CAM++ and WeSpeaker ResNet34 were not made the default.** Lower test AUC than ECAPA on the small set above.
- **Demucs: not the whole bag.** `htdemucs_ft` is a bag of 4 models with one-hot weights per source; running only the vocals model gives the same vocals with about a quarter of the compute. `shifts=1` applies one random shift, so the seed is fixed. Long audio is processed in 240 s chunks with 4 s overlap.
- **No torchaudio I/O.** In the original tool's environment torchcodec needed FFmpeg shared libraries and failed with a static FFmpeg build. Reading and writing uses soundfile, resampling uses scipy.
- **Left out of the original tools:** downloading from video sites, speech synthesis training, transcription, GUI, GPU locking, experiment environment variables.

## Limitations

- The numbers above were measured with the original tools, not re-measured with this library under the same conditions. Some parts were unified while porting, such as how a profile is built (original: whole reference clip + 3 s windows; here: 1.5 s windows over VAD regions with outlier removal).
- The utterance test used TTS voices, which may be easier to separate than real recordings (a guess; utterance-level results on real recordings were not measured).
- If a similar-sounding partner of the same gender and age lands in the target's group, their turns are kept.
- Shouting, whispering, singing or imitating voices can drop the target's own speech.
- Speech over loud music or game sound scores lower; separating the voice with `[separate]` helps.
- Decisions are per 1.5 s window, so segment edges can be 0.5-1 s off (`pad` adds a margin).
- `TurnConfig` drops replies shorter than `min_length` (1.5 s).
- Defaults are tuned for ECAPA cosine similarity; other embedders need new thresholds.
- Silero VAD runs at 16 kHz (input is converted automatically).

## Tests

```bash
pip install -e ".[dev]"
pytest                 # no models: clustering, threshold, smoothing, segments and the full flow on synthetic embeddings
pytest -m model        # needs torch and weights: ECAPA, Silero and Demucs smoke tests
python scripts/make_figures.py   # rebuild docs/images/
```

## License

voicesieve is MIT licensed ([LICENSE](LICENSE)). Dependencies and models (follow each distributor's terms):

| Component | License | extra |
| --- | --- | --- |
| numpy, scipy, scikit-learn, soundfile | BSD-3-Clause | none |
| PyTorch | BSD-3-Clause | `[models]`, `[separate]` |
| SpeechBrain | Apache-2.0 | `[models]` |
| Model `speechbrain/spkrec-ecapa-voxceleb` (trained on VoxCeleb) | Apache-2.0 | `[models]` |
| Silero VAD (code and weights) | MIT | `[models]` |
| Demucs | MIT (repository LICENSE; `htdemucs_ft` weights are downloaded from the Demucs distribution) | `[separate]` |

No model weights are included in this repository. Many speech synthesis models used for voice cloning add terms that forbid cloning a person's voice without consent; follow those terms too when you feed extracted speech into such a model.
