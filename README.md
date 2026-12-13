# voicesieve

録音の中から、指定した 1 人の声の区間だけを取り出す Python ライブラリ。

日本語 ・ [English](README.en.md)

![license MIT](https://img.shields.io/badge/license-MIT-0a58ca?style=flat-square)
![python 3.10-3.13](https://img.shields.io/badge/python-3.10%E2%80%933.13-0a58ca?style=flat-square)
![typed](https://img.shields.io/badge/types-py.typed-8a8f98?style=flat-square)

![合成した会話で、窓ごとの類似度と判定のスコア、残した区間を時間軸に並べた図](docs/images/hero.png)

<sub>合成データ（正弦波を「声」に見立て、192 次元の乱数ベクトルを埋め込みに使った会話）でライブラリを実際に動かした結果。上が正解、中が 1.5 秒の窓ごとの類似度（灰の点）と全段を通した判定のスコア（青の線）、下が残した区間。図は `scripts/make_figures.py` で作り直せる。</sub>

---

入力は「波形の配列（またはファイル）」と「その人だけが話している声のサンプル」、出力は「区間（開始・終了・類似度）のリスト」です。
会議の録音から自分の発言だけを抜く、インタビューの録音から話し手ごとに分ける、ある人の声だけのきれいな発話を集める、といった用途を想定しています。

> **他人の声を無断で使わないでください。** 抜き出した声は、声の複製（音声合成の学習）にも使えてしまいます。
> 本人の同意を得た録音だけを扱い、録音と利用に関する法令、使う音声合成モデルの利用条件に従ってください。

## 何が解けるのか

| 手段 | 返すもの | 困るところ |
| --- | --- | --- |
| 話者ダイアライゼーション（例: pyannote.audio） | 「誰がいつ話したか」を匿名のラベル（SPEAKER_00 など）で | どのラベルが目的の人かは別に決める必要がある |
| 話者照合を窓ごとにかけて閾値で切る | 窓ごとの「似ている／似ていない」 | マイク・部屋・BGM で録音ごとに類似度全体がずれる。声の似た相手は 1 窓では本人と同じくらいの値になる |
| **voicesieve** | 目的の人の区間（開始・終了・類似度） | 下の「制限」を参照 |

voicesieve は話者照合の窓ごとの類似度から出発し、**その録音の中の情報で判定を直します。**

- 録音の中で確実に本人と言える窓から「この録音での本人の声」を作り、プロファイルとの類似度と平均する（録音ごとのずれを打ち消す）
- 録音の中の声をクラスタに分け、窓ではなく**声のまとまり単位**で本人かを決める（元のツールの実際の録音で、まとまりの平均の声は本人 0.95 前後、声の似た相手 0.65 前後に分かれた）
- 相手の声が十分ある録音では、その録音の中で本人と相手を分ける線をロジスティック回帰で引き直す
- 2 人の声が重なった発話は、発話全体ではなく**中の最も低い窓**で見て落とす

閾値は、本人と他人の類似度の分布から誤りが最小になる点を自動で選びます。

## インストール

PyPI には登録していません。GitHub から入れます。

```bash
pip install "voicesieve[models] @ git+https://github.com/khrtz/voicesieve"
```

| extra | 入るもの | 用途 |
| --- | --- | --- |
| なし | numpy, scipy, scikit-learn, soundfile | 判定の計算だけ（埋め込みと VAD を自分で用意する場合） |
| `[models]` | torch, speechbrain, silero-vad | 既定の埋め込み（ECAPA-TDNN）と VAD（Silero） |
| `[separate]` | torch, demucs | BGM を落として声だけにする前処理 |
| `[all]` | 上の全部 | |

モデルの重みは初回に自動で取得します。ECAPA は Hugging Face の `speechbrain/spkrec-ecapa-voxceleb`（`~/.cache/voicesieve/` に保存、トークン不要）、Silero VAD は pip のパッケージに同梱、Demucs の `htdemucs_ft` は torch hub のキャッシュ（`~/.cache/torch/hub/checkpoints/`）に入ります。GPU があれば使い、無ければ CPU で動きます。

## 使い方

### 自分の発言だけを抜く

```python
from voicesieve import enroll, extract

# 自分だけが話している録音。合計 1 分ほどあると安定する
profile = enroll(["me_01.wav", "me_02.wav"])
profile.save("me.json")              # 次からは Profile.load("me.json")

segments = extract("meeting.wav", None, profile)   # 配列なら extract(wav, sr, profile)
for s in segments:
    print(f"{s.start:8.2f} - {s.end:8.2f}  similarity {s.similarity:.3f}")
```

他の人の声のサンプルがあれば `enroll(samples, negatives=[...])` に渡すと、閾値を両方の分布から決めます。

### 混じりのない発話だけを集める

会話の中の「ターン」ではなく、本人だけが話している発話をまるごと残し、他の人と重なった発話は理由つきで落とします。

```python
from voicesieve import UtteranceConfig, extract_detailed

ex = extract_detailed("interview.wav", None, profile, UtteranceConfig())
for s in ex.segments:
    print("keep", round(s.start, 2), round(s.end, 2), round(s.similarity, 3), round(s.window_min, 3))
for s, reason in ex.rejected:
    print("drop", round(s.start, 2), round(s.end, 2), reason)
```

### 声のサンプルが無いとき

複数の録音で一番多く・多くの録音で話している声を候補として返します。本人が 1 人で話す録音と、他の人と話す録音を混ぜると、本人の声だけが全部に共通するので選びやすくなります。**必ず聞いて確かめてから使ってください。**

```python
from voicesieve import discover

candidates = discover(["ep1.wav", "ep2.wav", "ep3.wav"])
profile = candidates[0].profile
print(candidates[0].n_recordings, candidates[0].share)
```

### BGM の上で話している録音

`[separate]` を入れ、先に声だけにしてから判定します。時間軸は元の録音と同じなので、区間はそのまま元の音に使えます。

```python
import soundfile as sf
from voicesieve import extract
from voicesieve.separate import VocalSeparator

wav, sr = sf.read("show.wav")
vocals = VocalSeparator().vocals_mono(wav, sr, 16000)
segments = extract(vocals, 16000, profile)
```

### 埋め込みモデルの差し替え

`sample_rate`・`name`・`embed(clips)` を持つものなら何でも使えます。既定値（閾値 0.45 など）は ECAPA のコサイン類似度で決めた値なので、別のモデルでは閾値を測り直してください。

```python
import numpy as np

class MyEmbedder:
    name = "my-model"
    sample_rate = 16000

    def embed(self, clips: list[np.ndarray]) -> np.ndarray:
        ...  # (N, D) の L2 正規化した埋め込みを返す

emb = MyEmbedder()
profile = enroll(samples, embedder=emb)
segments = extract(wav, sr, profile, embedder=emb)
```

VAD も `vad=関数(wav16k, sr) -> [(開始, 終了), ...]` で差し替えられ、`regions=[...]` で発話の区間を直接渡すこともできます。

## API の要点

| 名前 | 内容 |
| --- | --- |
| `enroll(samples, sr=None, *, negatives=None, embedder=None, vad=None) -> Profile` | 本人だけの録音からプロファイルを作る。閾値は leave-one-out（そのサンプル抜きで作った声との類似度）で測る |
| `discover(recordings, sr=None, *, top=3, ...) -> list[Candidate]` | 複数の録音に共通してよく話す声を順位付きで返す |
| `extract(audio, sr, profile, config=None, *, embedder=None, vad=None, regions=None) -> list[Segment]` | 区間のリスト |
| `extract_detailed(...) -> Extraction` | 窓ごとの類似度・スコア、声のグループ、落とした発話と理由も返す |
| `TurnConfig` | 会話の中のターンを取る（既定）。窓・適応・グループ・回帰・平滑化・区間化の値 |
| `UtteranceConfig` | 混じりのない発話を丸ごと取る。全体 0.45・窓の最小 0.25 など |
| `Segment` | `start`, `end`（余白込み）, `core_start`, `core_end`, `similarity`, `window_min` |
| `Profile` | `embedding`, `threshold`, `model`, `save()`, `load()`（JSON） |
| `Embedder`（Protocol）, `EcapaEmbedder`, `SileroVAD` | 差し替え可能な部品と既定の実装 |
| `voicesieve.separate.VocalSeparator` | Demucs で声だけにする（`[separate]`） |
| `voicesieve.scoring`, `voicesieve.threshold` | 各段の関数（`anchor_adapt`, `group_adjust`, `discriminate`, `smooth_scores`, `suggest_threshold`） |

チューニングの値はすべて `TurnConfig` / `UtteranceConfig` の名前付きの既定値にあり、値ごとの説明は [`src/voicesieve/config.py`](src/voicesieve/config.py) にあります。

## しくみ

![処理の流れ。音声、声だけにする前処理、発話の区間のあと、TurnConfig と UtteranceConfig の 2 つの流れに分かれる](docs/images/pipeline.png)

**TurnConfig（会話の中のターン）**

1. 発話の区間（Silero VAD）を 1.5 秒の窓（0.75 秒ずらし）に分け、窓ごとに ECAPA の埋め込みを取る
2. プロファイルとの類似度が 閾値 + 0.1 以上の窓（確実に本人）が 20 以上あれば、その平均を「この録音での本人の声」とし、2 つの類似度の平均をスコアにする
3. 閾値 − 0.25 より上の窓を、コサイン距離 0.7 の平均連結でクラスタに分ける。まとまりの平均の声とプロファイルの類似度が 0.75 以上なら本人のまとまり。本人のまとまりの窓は 閾値 − 0.12 以上で本人、他人のまとまりの窓は 閾値 + 0.12 以上のときだけ本人とする。8 秒以下の発話は、中の窓の多数決でそろえる
4. 他人のまとまりの窓が 150 以上（かつ全体の 5 % 以上）、確実な本人の窓が 50 以上あれば、その 2 つでロジスティック回帰を学び、確率をスコアに直す。相手の少ない録音（1 人で話す録音）では何もしない
5. 同じ発話の中だけで前後 2 窓の中央値をとってならす
6. 閾値以上の窓をつなぎ、1 秒未満の間は埋め、1.5 秒未満は捨て、120 秒を超えたら後半のいちばん静かな所で分け、前後に 0.3 秒の余白を付ける

**UtteranceConfig（混じりのない発話）**

1. 0.3 秒未満の間をつなぎ、15 秒を超える発話は音量の谷で 1.5〜15 秒に分け、前後に 0.1 秒の余白を付ける
2. 発話全体の埋め込みと、中の 1.5 秒の窓の埋め込みを取る
3. 1 回目: 全体の類似度 0.45 以上かつ窓の最小 0.25 以上の発話を残す
4. 残った発話の上位 50 %（長さで重み付け）の重心とプロファイルを足して、重心を作り直す
5. 2 回目: 同じ 2 つの条件と、長さ 1〜20 秒で判定し、落とした発話には理由を付ける

**閾値の自動選択**

![本人と他人の類似度の分布と、閾値ごとの誤りの割合](docs/images/threshold.png)

<sub>合成データ（192 次元の乱数ベクトル）。本人の取りこぼしと他人の受け入れの合計が最小になる点を選ぶ。最小が幅を持つときはその中央。結果は 0.3〜0.6 に収める。</sub>

本人の声だけのとき（`enroll` に `negatives` を渡さないとき）は、本人の類似度の下位 10 % から 0.05 引いた値にし、上限を 0.45 にします（元のツールで、ECAPA では他人がまず届かなかった値）。

## 実測の数値

数値はすべて、このライブラリの元になった 2 つの私的なツールで測ったものです。**このライブラリの形に整えてから測り直してはいません**（下の「制限」を参照）。

### 混じりのない発話（UtteranceConfig）

条件: 音声合成（TTS）で作った 3 人の声の試験用の録音、BGM を 6 dB で重ねたもの。Demucs で声だけにしてから判定、乱数は固定。類似度は作り直した重心とのコサイン（ECAPA）。

| 項目 | 値 |
| --- | --- |
| 目的の人の発話の類似度 | 0.474〜0.870 |
| 声の似た女性の発話 | 0.005〜0.386 |
| 男性の発話 | 0.025〜0.293 |
| 2 人が重なった発話（全体） | 0.131〜0.621 |
| 2 人が重なった発話（窓の最小） | 0.079〜0.193 |
| 時間の再現率（既定の全体 0.45・窓 0.25） | **0.901** |
| 時間の適合率（同） | **1.000**（混入 0） |
| 時間の適合率（窓の条件を外したとき） | 0.925 |

![実測の類似度の範囲と、窓の最小の条件の有無による適合率](docs/images/measured.png)

重なった発話は全体で見ると 0.621 まであり、全体の閾値 0.45 を超えるものがあります。窓の最小で見ると 0.193 以下に落ちるので、窓の条件で落とせます。目的の人と似た声の人の差は 0.088（0.474 と 0.386）しかありませんでした。

### 会話の中のターン（TurnConfig）

条件: 実際の会話の録音（元のツールの README の目安。件数などの条件は記録されていない）。

| 項目 | 値 |
| --- | --- |
| まとまりの平均の声とプロファイルの類似度 | 本人 0.95 前後、声の似た相手 0.65 前後 |
| 区間ごとの平均の類似度の目安 | 本人 0.5〜0.7、他人はたいてい 0.35 以下 |

### 埋め込みモデルの比較

条件: 人が答えを付けた窓（本人と他人）での、プロファイルとの類似度そのまま（適応なし）の AUC。test は小さく、値は不安定です。

| モデル | dev AUC | test AUC |
| --- | --- | --- |
| ECAPA-TDNN（SpeechBrain, VoxCeleb） | 0.961 | **0.711** |
| CAM++ | 0.948 | 0.511 |
| ResNet34（WeSpeaker） | 0.740 | 0.533 |

![埋め込みモデルごとの dev と test の AUC](docs/images/models.png)

この比較から既定を ECAPA にしました。同じ比較で、録音の中で適応したスコアの ECAPA の test AUC は 0.733 でした。

### Demucs で声だけにする速さ

| 項目 | 値 |
| --- | --- |
| 248 秒の音声の vocals | 9.7 秒（vocals 担当の 1 モデルだけ、作者の GPU: RTX 3080 10 GB） |
| GPU のメモリ（reserved） | 772 MB |
| 乱数を固定しないとき | 同じ録音で 84 区間／36 残す と 83 区間／34 残す に分かれた |
| `random.seed(0)` で固定したとき | 区間の一覧が完全に一致 |

## 設計の判断と試して捨てたもの

- **窓は 1.5 秒、ずらしは 0.75 秒。** 元のツールの値をそのまま使っています（他の長さとの比較は記録に残っていません）。0.5 秒未満の発話は判定しません。
- **プロファイルだけの類似度は捨てた。** 録音ごとのマイクや BGM の違いで、本人でも 0.4 台に落ちることがありました。録音の中の確実な本人の窓との類似度と平均します。
- **窓ではなく声のまとまりで決める。** 1 窓では似た声の相手が本人と重なりますが、同じ人の窓を集めた平均はぶれが小さく、はっきり分かれます。
- **1 人で話す録音では回帰を学ばない。** 少ない相手の窓から線を学ぶと、本人の声まで削れました。他人のまとまりが 150 窓以上（かつ 5 % 以上）あるときだけ使います。
- **ならしは発話の中だけ。** 発話をまたいでならすと、相手の発言にはさまれた本人の短い返事が消えました。
- **重なった発話は窓の最小で落とす。** 全体の類似度だけでは適合率 0.925 で、窓の条件を足すと 1.000 になりました。
- **閾値は leave-one-out で測る。** プロファイルを作ったサンプルでそのまま測ると甘く出ます。
- **CAM++ と WeSpeaker の ResNet34 は既定にしなかった。** 小さな test で ECAPA より低い AUC でした（上の表）。
- **Demucs は組の全体を回さない。** `htdemucs_ft` は 4 つのモデルの組で、source ごとの重みが one-hot です。vocals を受け持つ 1 つだけを回せば結果は同じで、計算は約 1/4 です。`shifts=1` はランダムなずらしを 1 回かけるので、乱数を固定します。長い音声は 240 秒ずつ 4 秒重ねて処理します。
- **torchaudio の入出力は使わない。** 元のツールの環境では、torchcodec が FFmpeg の共有ライブラリを必要とし、静的ビルドの FFmpeg では読み込めませんでした。読み書きは soundfile、標本化周波数の変換は scipy です。
- **元のツールから持ってこなかったもの:** 動画サイトからの取得、音声合成の学習、文字起こし、GUI、GPU のロック、実験用の環境変数。

## 制限・既知の課題

- 上の数値は元のツールで測ったもので、このライブラリに移してから同じ条件で測り直していません。移すときに、プロファイルの作り方（元: 参照の全体と 3 秒の窓 → ここ: VAD の区間の 1.5 秒の窓と外れ値の除外）など一部を共通にしました。
- 発話の試験は TTS の声でした。TTS の声どうしは実際の録音より分けやすいかもしれません（推測。実際の録音の発話単位では測っていません）。
- 同じ性別・年代の似た声の相手が、本人のまとまりに入ってしまうと、その発言は残ります。
- 叫び、ささやき、歌、声まねなど、いつもと違う声の本人は落ちることがあります。
- 大きな BGM やゲーム音の上の発言は類似度が下がります。`[separate]` で声だけにすると改善します。
- 判定は 1.5 秒の窓単位なので、区間の境目は 0.5〜1 秒ほどずれることがあります（`pad` で余白を付けています）。
- `TurnConfig` では、1.5 秒（`min_length`）より短い返事は捨てます。
- 既定値は ECAPA のコサイン類似度に合わせた値です。別の埋め込みモデルでは測り直しが必要です。
- Silero VAD は 16 kHz で動かしています（入力は自動で変換します）。

## テスト

```bash
pip install -e ".[dev]"
pytest                 # モデル不要。合成の埋め込みでクラスタリング・閾値・平滑化・区間化・全体の流れを確かめる
pytest -m model        # torch とモデルの重みが要るもの（ECAPA・Silero・Demucs の動作確認）
python scripts/make_figures.py   # docs/images/ の図を作り直す
```

## ライセンス

voicesieve は MIT ライセンスです（[LICENSE](LICENSE)）。依存とモデルのライセンスは次のとおりです（それぞれの配布元の表記に従ってください）。

| もの | ライセンス | 入る extra |
| --- | --- | --- |
| numpy, scipy, scikit-learn, soundfile | BSD-3-Clause | なし |
| PyTorch | BSD-3-Clause | `[models]`, `[separate]` |
| SpeechBrain | Apache-2.0 | `[models]` |
| モデル `speechbrain/spkrec-ecapa-voxceleb`（VoxCeleb で学習） | Apache-2.0 | `[models]` |
| Silero VAD（コードと重み） | MIT | `[models]` |
| Demucs | MIT（リポジトリの LICENSE。`htdemucs_ft` の重みは Demucs の配布元から取得） | `[separate]` |

モデルの重みはこのリポジトリに含めていません。声の複製に使う音声合成モデルの多くは、本人の同意のない声の複製を禁じる利用条件を別に置いています。抜き出した声をそうしたモデルに使うときは、その条件にも従ってください。
