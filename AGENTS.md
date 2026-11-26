# AGENTS.md

이 저장소에서 작업하는 에이전트와 사람이 따르는 규칙입니다.

## 프로젝트

UNIST "Optimization for AI" (AI51101, 2026 가을) 팀 프로젝트입니다.

- **주제**: offline RL에서 optimizer를 바꾸면 성능과 학습 동역학이 어떻게, 왜 달라지는가.
- **알고리즘**: IQL(value 학습이 policy와 독립)과 ReBRAC(critic 타깃이 policy에 의존).
- **벤치마크**: OGBench state 기반 singletask.
- **기반 코드**: [seohongpark/fql](https://github.com/seohongpark/fql) (JAX/Flax, MIT). 가져온 파일에는 출처와 라이선스를 유지합니다.

수업 자료는 `course_materials/`(symlink, git 미추적)에 있습니다. 과제 요구사항은 `course_materials/ch0.pdf` 14~15쪽입니다. 이 폴더의 내용은 수정하지 않습니다.

## 과제가 요구하는 것

제출물은 7쪽 리포트, GitHub 코드 저장소, 발표입니다. 코드에 대한 요구는 다음과 같습니다.

- clean, documented, reproducible: **scripts + config + README**
- 모든 방법을 **같은 compute budget**, 같은 실험 프로토콜로 비교
- **모든 실험 설정을 보고**해서 재현 가능하게 할 것

따라서 저장소는 "README의 명령을 순서대로 실행하면 리포트의 모든 표와 그림이 다시 나온다"를 만족해야 합니다.

## 환경

- Python과 의존성은 `uv`로만 관리합니다. `pip install`을 직접 쓰지 않습니다.
- 의존성을 바꾸면 `pyproject.toml`과 `uv.lock`을 같은 커밋에 넣습니다.
- 실행은 `uv run ...` 형태로 합니다.

## Git

- 작업은 worktree에서 합니다: `git worktree add .worktrees/<branch> -b <branch>`. `main`은 항상 실행 가능한 상태로 둡니다.
- 커밋은 의미 단위로 나눕니다. 한 커밋에 한 가지 변경만 넣고, 리팩터링과 동작 변경을 섞지 않습니다.
- 커밋 메시지는 명령형 영어 한 줄 요약으로 쓰고, 필요하면 본문에 이유를 적습니다.
- rebase, squash, force push, push는 사용자가 요청할 때만 합니다.
- 데이터셋, 체크포인트, wandb 로그, 실행 결과(원본과 집계 모두)는 커밋하지 않습니다.

## 실험 규칙

공정성이 이 프로젝트의 핵심이므로 아래는 예외 없이 지킵니다.

- **튜닝 예산 동일**: 모든 optimizer는 같은 크기의 learning rate 격자와 같은 seed 수로 튜닝합니다. 기본값에 맞춰진 Adam만 유리해지지 않도록, optimizer별 고유 하이퍼파라미터는 해당 논문의 기본값으로 고정하고 그 값을 config에 명시합니다.
- **학습 예산 동일**: gradient step 수, batch size, 네트워크 구조, 평가 주기와 에피소드 수를 모두 같게 둡니다. step당 비용이 다른 방법(예: SAM)은 step 기준과 wall-clock 기준 결과를 둘 다 보고합니다.
- **튜닝과 최종 평가 분리**: learning rate 선택에 쓴 seed와 최종 보고에 쓰는 seed를 분리합니다.
- **알고리즘 하이퍼파라미터 고정**: expectile, alpha 등은 기반 코드의 task별 권장값을 쓰고 optimizer에 따라 바꾸지 않습니다.
- **통계**: 최종 결과는 seed 5개 이상, 평균과 신뢰구간으로 보고합니다.
- **설정은 config에만**: 하이퍼파라미터를 코드에 하드코딩하지 않습니다. 모든 run은 해석된 전체 config와 git commit hash를 결과 폴더에 저장합니다.
- **숫자의 출처**: 리포트와 README의 모든 숫자와 그림은 커밋된 스크립트가 원본 로그에서 생성한 것이어야 합니다. 손으로 옮겨 적지 않고, 돌리지 않은 결과를 쓰지 않습니다.
- **실패한 run도 기록**: 발산하거나 NaN이 난 run은 빼지 않고 실패로 집계합니다.

## 코드 규칙

- 기반 코드의 스타일을 따릅니다: `ruff`, 줄 길이 120, 작은따옴표.
- optimizer 관련 코드는 한 모듈에 모으고, agent 코드는 config에서 받은 optimizer를 쓰기만 합니다. 기반 코드와의 차이를 작게 유지합니다.
- optimizer는 네트워크 모듈별(value, critic, actor)로 따로 구성할 수 있어야 합니다. target network 파라미터에는 어떤 update나 weight decay도 적용되지 않아야 합니다.
- 새 optimizer를 추가하면 최소한 "작은 문제에서 loss가 줄어든다"와 "target 파라미터가 변하지 않는다"를 확인하는 테스트를 함께 넣습니다.
- 진단 지표(Q값, update 크기 등)는 학습 결과에 영향을 주지 않는 방식으로 기록합니다.

## 실험 기록 (studies)

측정이나 조사는 모두 `studies/NN_<slug>/` 아래의 study로 합니다. 채팅에서 돌려 보고 답하는 것으로 끝내지 않습니다.

- **질문과 가설은 코드에**: study의 `sweep.py` 또는 측정 스크립트 맨 위 docstring에 무엇을 보려는지, 가설(H1, H2 …)과 각 가설을 무엇으로 판정하는지를 적습니다. study마다 README를 따로 만들지 않습니다.
- **명령은 `run.sh`에**: 실제로 실행한 명령을 기계(desktop, server1 …)별로 전부 적습니다. Slurm 자원(`--gres`, `--cpus-per-task`, `--mem`)은 기계 간에 같게 두고, 다르면 이유를 주석으로 남깁니다.
- **가설이 결과보다 먼저**: 실행 전에 `Add study NN: <질문>` 커밋(코드, 가설, `run.sh`)을 하고, 실행 후 `Record findings of study NN` 커밋에서 `studies/README.md`의 status와 finding을 채웁니다.
- **결과 파일**: `studies/NN_<slug>/results/<machine>/`에 둡니다. git에는 올리지 않습니다. 측정 스크립트는 기계 정보, git commit, 실행 명령을 결과 옆에 함께 저장합니다.
- **HTML로 확인**: 결과를 내거나 갱신하면 `uv run python -m analysis.report`로 `studies/index.html`과 study별 `results/index.html`을 다시 만듭니다. 사용자는 `python -m http.server --directory studies`로 띄워 폰 브라우저(Tailscale)에서 봅니다. 그림은 PDF와 함께 PNG로도 저장하고, 새 종류의 결과 파일이 생기면 report가 그것을 보여주는지 확인합니다.
- **목차**: `studies/README.md`의 표가 유일한 목차입니다. finding은 한두 문장으로, 가설별 판정(지지, 기각, 판단 불가)이 드러나게 씁니다.
- study에 기록되지 않은 숫자를 근거로 주장하지 않습니다. 부득이 언급할 때는 기록되지 않은 값임을 밝힙니다.

## 저장소 구조

구조가 바뀌면 이 절과 README를 함께 갱신합니다.

```
optim/      optimizer 생성 (Muon 변형 포함)
rl/         IQL, ReBRAC 학습 코드 (기반 코드에서 가져옴), 진입점 rl/train.py
cifar/      CIFAR-10 대조군 학습, 진입점 cifar/train.py
configs/    task 하이퍼파라미터, learning rate 격자, run 생성 함수
studies/    질문별 실험: run 목록 또는 측정 스크립트, run.sh, results/ (미추적)
scripts/    study 실행 (run_sweep.py, Slurm job array)
analysis/   로그 집계, 그림 생성
tests/      optimizer 테스트
```
