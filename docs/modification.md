# 재현 실험 코드 수정

Yoon(2023)의 저자는 논문의 실험을 재현하기 위한 코드를 [깃허브 저장소](https://github.com/soyoung97/Standard_Korean_GEC)를 통해 제공하고 있다. 그러나, 달라진 환경의 호환성 문제 때문에 저자의 레거시 코드가 작동하지 않거나 저자의 의도와 다르게 작동하는 점이 있다. 본 문서는 이를 수정한 내용에 대한 상세 설명이다.


## 1. 저자 제공 코드

저자가 제공하고 있는 코드는 두 종류이다.

우선, [`src/KoBART-gec/`](https://github.com/soyoung97/Standard_Korean_GEC/tree/dfe0af9db60078edf9e35400d1a9e96148846050/src/KoBART-gec) 디렉토리에는 논문 작성을 위해 사용한 코드(이하 논문 코드)가 수록되어 있다. [저장소의 루트](https://github.com/soyoung97/Standard_Korean_GEC/tree/dfe0af9db60078edf9e35400d1a9e96148846050)에 저장되어 있는 코드(이하 레거시 코드)는 공개용으로 정리한 실행 코드로, README에서는 레거시 코드를 사용하도록 안내하고 있다. 

재현 실험을 위해서는 레거시 코드를 기본으로 사용하여 수정하였고(수정본은 이 저장소의 `gec/`), 논문 코드는 학습, 생성 설정과 모델, 학습률 설정을 위해 참고하였다.

| 항목 | 레거시 코드 (`run.py`·`model.py`·`dataset.py`) | 논문 코드 ([`src/KoBART-gec/`](https://github.com/soyoung97/Standard_Korean_GEC/tree/dfe0af9db60078edf9e35400d1a9e96148846050/src/KoBART-gec)) |
| --- | --- | --- |
| 용도 | 공개용으로 정리한 실행 코드 (저자 README가 안내) | 논문 수치를 낸 실험 코드 |
| 환경 | transformers 4.8.1, PyTorch Lightning 1.1.0, torch 1.7.1 | transformers 4.0.0 (이하 동일)|
| 언어 모델 | `hyunwoongko/kobart` | `skt/kobart-base-v1` (`kobart` pip 패키지 설치) |
| 학습률 스케줄 | linear, warmup 기본값 0.0 | cosine, warmup 0.1 |
| lr 기본값 | 5e-5 | 3e-5 |
| 체크포인트 저장 | 10 epoch마다 전부 저장 (`every_n_epochs=10`, `save_top_k=-1`) | 검증 GLEU 최고 1개 (`save_top_k=1`) 후 `trainer.test` |
| 재현 방식 | `--recipe root` | `--recipe legacy` |


## 2. 레거시 코드와 실험 환경 문제

레거시 코드와 논문 코드는 실험 환경에서 그대로 작동하지 않는다. 그 원인은 크게 라이브러리 환경 차이와 디코더 마스킹 토큰 문제로 들 수 있다.

### 2.1. 라이브러리 환경 차이

레거시 코드를 작성한 환경은 다음과 같다. 

- 언어 모델 : `hyunwoongko/kobart`(레거시 코드) / `skt/kobart-base-v1`(논문 코드)
- `PyTorch Lightning 1.1.0`
- `transformers 4.0.0`
- GPU : V100(Cuda 11.0)

반면, 재현 실험을 진행한 환경을 다음과 같다.

- 언어 모델 : `skt/kobart-base-v1`
- `PyTorch Lightning 2.6.6`
- `transformers 4.44.2`
- GPU : RTX 5090(Cuda 12.8)

이러한 환경 차이 때문에 생기는 문제는 다음과 같다.

- 데이터 전처리 문제 : `hyunwoongko/kobart`와 `skt/kobart-base-v1`에서 데이터 토큰화 형식이 다름

- 드랍아웃 문제 : `PL=1.1`에서는 학습 시작 시 `model.train()`을 호출하여 드랍아웃이 자동으로 적용되지만, `PL=2.x`에서는 `model.train()`을 호출하지 않아 별도 명시하지 않는 경우 드랍아웃이 적용되지 않음

드랍아웃 문제는 매 학습시마다 `model.train()`을 명시적으로 호출하도록 설정하여 드랍아웃이 적용되도록 수정하였다.

데이터 전처리 문제는 [2.2](#22-디코더-마스킹-토큰-문제)에서 후술한다.

### 2.2. 디코더 마스킹 토큰 문제

둘째, 레거시 코드는 디코더의 마스킹 토큰을 0번으로 하드 코딩한다. 이 방식에는 두 가지 문제가 있다. 우선, `kobart` 모델에서는 문장의 시작을 알리는 `<bos>` 기호가 0번으로 할당되어 있어서 마스킹 토큰과 충돌한다. 따라서 `<bos>`와 마스킹의 차이를 구별할 수 없게 된다. 이보다 좀 더 큰 문제는, 레거시 코드의 기본 모델인 `hyunwoongko/kobart`에서는 교정문을 생성하는 디코더 단계로 들어가기 전 데이터의 앞 뒤에 `<bos>`, `<eos>`를 붙이는 방식으로 후처리를 한다는 점이다. 이 때문에 모델에 들어가는 오류문 데이터의 구조가 `<bos>` [오류 문장 토큰] `<eos>` `<bos>` [마스킹 토큰] 형태가 되는데, `<bos>`와 마스킹 토큰이 동일하게 0번으로 입력이 되면서 디코더에서는 0번이 문장의 시작을 알리는 구조인지 마스킹 토큰인지를 구별할 수 없게 된다.

이 코드가 레거시에서는 문제가 되지 않았지만 실험 환경에서 문제가 되는 이유는 `transformers>=4.8`에서 예외 처리 규칙이 달라졌기 때문이다. 레거시 코드를 작성했던 `transformers 4.0.0`에서는 `<bos>`와 첫 디코더 토큰이 모두 0으로 입력이 되어 처리 결과가 `NaN`이 나오는 경우 가장 처음의 0번을 자동으로 삭제하는 처리를 했지만, `transformers>=4.8`에서는 이런 예외 처리 규칙이 없어졌다. 대신, `NaN`을 방지하기 위해 0으로 마스킹 처리된 토큰을 전부 풀어서 처리한다. 

이 때문에 레거시 코드를 이용하여 학습하는 경우 학습 단계에서는 교정문 생성 과정에서 교정문이 누설되고, 모델이 학습 데이터에 과적합되기 때문에 테스트 데이터를 이용한 교정문 생성에서는 성능이 급격하게 저하되는 문제가 발생했다. `Kor-learner` 데이터의 seed=0 기준으로 비교한 결과는 아래와 같다.

| 구분 | 상세 | 검증 GLEU (best epoch) | 테스트 GLEU | P | R | F0.5 |
| --- | --- | --- | --- | --- | --- | --- |
| 레거시 | 디코더 누설 있음 | 32.50 (1) | 32.12 | 20.57 | 14.01 | 18.81 |
| 마스킹 수정 | 디코더 누설 없음 | 42.23 (5) | 40.86 | 42.02 | 19.04 | 33.85 |11111
| 마스킹 수정 + 드롭아웃 | 기본값 0.1 적용 | 47.19 (3) | 45.38 | 42.88 | 25.38 | 37.68 |
| 저자 제공 체크포인트 | 실험 설계 기준으로 채점 | 46.91 | 45.30 | — | — | — |
| 논문 표6 | 3-seed 평균 | 46.94 | 45.06 | 43.35 | 24.54 | 37.58 |


## 3. 레거시 코드와 동일성 점검

실험 코드 작동 결과를 레거시 코드 및 데이터와 비교하여 다음 항목을 기준으로 동일성을 점검하였다.

| 항목 | 점검 방법 | 결과 |
| --- | --- | --- |
| self-GLEU | Kor-Learner·Native·Lang8 검증·테스트 데이터 원문을 검사 | 모두 논문과 소수점 둘째 자리까지 일치 |
| 토크나이저 | 레거시 SKT 토크나이저 파일과 비교 | 전체 데이터 155,547쌍 인코딩 결과 출력값 동일 |
| 가중치 | 레거시 코드와 가중치값 비교|  < 0.0 범위에서 동일 |
| 모델 계산·빔서치 | transformers 4.0.0 + torch 1.7.1 환경(CPU)에서 같은 체크포인트로 비교 | 생성 256/256 토큰 일치, logits 차이 ≤ 9e-5 |
| 정답 M² | 공식 `native_test.m2`를 현재 [KAGAS](https://github.com/soyoung97/Standard_Korean_GEC/tree/dfe0af9db60078edf9e35400d1a9e96148846050/KAGAS)로 재생성해 비교 | 2632/2634 블록 일치 |
| 평가 파이프라인 | 저자 체크포인트(run 122)를 실험 파이프라인으로 채점 | 검증 GLEU 46.91 / 저자 기록 46.9129 / 테스트 GLEU 45.30 |
| 학습 설정 | yaml·체크포인트의 lr 스케줄(step 1244에서 2.25e-5)·AdamW 설정 비교 | lr 스케줄(step 1244에서 2.25e-5) / AdamW 설정 모두 legacy recipe와 일치 |


## 4. 실험 환경 

- **환경:** Ubuntu 24.04, RTX 5090 32GB, Python 3.12.3, torch 2.11.0+cu128, pytorch-lightning 2.6.6, transformers 4.44.2, numpy 1.26.4
- **모델:** `skt/kobart-base-v1` (123.9M)
- **학습:** lr 3e-5(시나리오 1) / 1e-5(시나리오 2), batch 64, 10 epoch, max_seq_len 128, AdamW(`correct_bias=False`, weight decay 0.01), cosine 스케줄 + warmup 0.1, gradient clipping 1.0, dropout 0.1, fp32, 단일 GPU, seed 0/1/2
- **생성:** beam 4, max_length 128, eos 1, 생성 시작 토큰 0, repetition_penalty 없음
- **평가:** GLEU(`metric/gleumodule.py`), M²(`metric/m2scorer`, 정답은 데이터의 공식 `<data>_test.m2`)
- **소요 시간:** 총 11시간 35분 / 21 run, 2026-09-25 22:42 ~ 2026-09-26 10:17 (Native 약 9.5분, Kor-Learner 15분, Lang8 53분, Union 75분)


## 5. 원본 대비 변경 사항

| 파일 | 내용 |
| --- | --- |
| `gec/run.py` | PL 2.x Trainer, `--recipe {root,legacy}`, `--data` 기반 데이터 경로, 검증 GLEU 최고 체크포인트 1개 저장, `--resume_finetune`(시나리오 2), `--eval_test`, `--run_id`, 실행마다 특수 토큰 기록 |
| `gec/model.py` | PL 2.x 훅(`on_*_epoch_end`), **디코더 첫 토큰 비마스킹**(`make_decoder_attention_mask`), **학습 epoch마다 `train()`으로 dropout 활성화**, 스케줄러·생성 설정 인자화, 고장 난 M² 블록 제거 |
| `gec/tokenizer_setup.py` (신규) | `skt/kobart-base-v1` 토크나이저 로딩(recipe별 `<s>…</s>` 부착 여부)과 특수 토큰·config 검사 |
| `gec/tools/` (신규) | 실행(`run_one.sh`, `run_all.sh`), 점검(`check_special_tokens.py` 등), 요약(`summarize_runs.py`), 진단 스크립트 |

논문 재현에는 `--recipe legacy`를 쓴다. 논문 실험 코드([`src/KoBART-gec`](https://github.com/soyoung97/Standard_Korean_GEC/tree/dfe0af9db60078edf9e35400d1a9e96148846050/src/KoBART-gec))와 같은 조건이다: SKT 토크나이저 형식(`<s>…</s>` 미부착), cosine 스케줄 + warmup 0.1, gradient clipping 1.0, 생성 시작 토큰 0, repetition_penalty 없음. `root`는 비교용으로만 남겼다. 최신 transformers에서는 디코더 누설을 피할 수 없어 점검에서 실패한다.

## 6. 실행

### 6.1. 준비

디렉토리는 다음 구조에 맞춰 구성한다.

```
<work>/
├── 26-13_PHDQ_BART/          # 이 저장소 (명령은 여기서 실행)
├── data/Preprocessed/<data>/<data>_{train,val,test}.txt, <data>_test.m2
└── .cache/                    # HF·pip·torch 캐시, 레거시 토크나이저
```

실행에 필요한 가상환경과 결과를 저장할 디렉토리를 아래 절차에 따라 준비한다. 

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install "pytorch-lightning>=2.5" "transformers>=4.38,<4.45"
pip install "numpy<2" pandas scikit-learn sentencepiece
pip install konlpy soylemma soynlp jamo pytz hunspell spacy tqdm   # hunspell 빌드에 python3.12-dev, libhunspell-dev 필요

# 캐시를 작업 디렉토리 안에 고정 (.venv/bin/activate 끝에 추가)
export XDG_CACHE_HOME="$(cd ..; pwd)/.cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip" TORCH_HOME="$XDG_CACHE_HOME/torch"

# 레거시 SKT 토크나이저·가중치 (특수 토큰 점검의 기준, 위치는 KOBART_LEGACY_DIR로 변경 가능)
mkdir -p ../.cache/kobart_legacy && cd ../.cache/kobart_legacy
for f in kobart_base_tokenizer_cased_cf74400bce.zip kobart_base_cased_ff4bda5738.zip; do
  curl -sSL -o $f https://huggingface.co/skt/kobart-base-v1/resolve/main/legacy/$f && unzip -oq $f
done
cd -
```

코드는 아래 명령어를 통해 실행한다.

```bash
mkdir -p logs
python3 -m gec.tools.check_special_tokens legacy  # 토크나이저·config·디코더 누설 점검 (종료 코드 0이어야 함)
bash gec/tools/run_all.sh <tag>                   # 21 run 전체 (tmux 권장, RTX 5090에서 약 12시간)
bash gec/tools/run_one.sh <data> <run_id> <seed> <lr> legacy [init_ckpt]   # 개별 run: 점검 → 학습 → 테스트 → M²
python3 gec/tools/summarize_runs.py logs/runs.log <tag>                    # 3-seed 평균 vs 논문 Table 6
```

체크포인트는 `outputs/<data>/<run_id>/model_ckpt/`, 생성 결과는 `outputs/generation/<data>/<run_id>/epoch<N>/{val,test}/`에 저장된다.
