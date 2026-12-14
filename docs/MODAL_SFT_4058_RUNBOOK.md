# 4,058 对正式训练操作手册

每个模型、条件和 seed 独立训练。单任务使用一张 A100 40GB，一批最多同时跑两个任务。使用冻结数据、BF16 LoRA 和三个完整 epoch。CPU 负责下载、分词、校验和镜像构建。训练从只读 Volume 加载模型，并将 checkpoint 写入独立的输出 Volume。

## 授权和免费额度

在 Regina 的 Chrome 打开 Modal，选 `ronghuang14` 工作区。CLI 和浏览器的登录状态各自独立。以下命令创建本地环境，并打开浏览器完成 CLI 授权。

```bash
cd /Users/ronghuang/NEU/CS6120/final_project/NLP_Project_Group
python3.12 -m venv "$HOME/.venvs/modal-sft-4058"
source "$HOME/.venvs/modal-sft-4058/bin/activate"
python -m pip install modal==1.6.4
modal setup
modal app list
```

每批启动前，在 [Modal 账单页](https://modal.com/settings/ronghuang14/usage)核对本期剩余 credits、已使用金额和总用量上限。2026-11-29 查到 Nov 1–30 账期剩余 $30、已用 $0、Usage limit $30。以实际启动时的余额为准。`--credits` 填当时可用的免费余额。调度器留出至少 10%，并用 GPU、CPU、内存和最大任务时长计算整批预留额度。镜像构建、下载和持久存储也可能消耗额度。应用内估算需要和 Modal 实际账单核对。[Modal 价格](https://modal.com/pricing) · [Modal 预算说明](https://modal.com/docs/guide/budgets)

`seed42_second_round` 先完成 Qwen Original，可以同时启动 Llama Reduced。GPU 容器在加载权重前检查实际的 A100 型号。Modal 有时会分配到 80GB A100，此时该任务会提前退出并保留日志。把本批日志里的 `controller_call` 传给 `seed42_llama_followup`，后续 CPU 控制器会等待第一批成功，再核验已保存的结果。`--round-cap` 是两批合计可用的预算，填入扣除账单延迟和安全余量后的金额。控制器根据第一批记录的用时与两批资源预留，决定是否启动 Llama Enhanced 和 Original。第二批只在完整训练的预留费用足够时开始，最多同时运行两个任务。

当前挂牌价为 A100 40GB $0.000583/秒、CPU $0.0000131/物理核/秒、内存 $0.00000222/GiB/秒。官网列出 Volume 每月 1 TiB 免费，超额 $0.09/GiB/月。Starter 每月含 1 TiB 网络出站流量，超额 $0.04/GiB。[Modal 价格](https://modal.com/pricing)

## 无卡准备和独立校验

取得 [Llama 官方模型](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct)的下载权限。将只读 Hugging Face token 存入 Modal Secret `nlp-huggingface`，字段名 `HF_TOKEN`。也可用该账户的本地 `hf auth login` 先验证分词。Token 仅供 CPU 下载使用。

```bash
python -m src.training.formal_sft_4058 verify
modal run -m scripts.modal.modal_sft_4058::prepare --model qwen
modal run -m scripts.modal.modal_sft_4058::validate --model qwen
modal run -m scripts.modal.modal_sft_4058::prepare --model mistral
modal run -m scripts.modal.modal_sft_4058::validate --model mistral
SFT_USE_HF_SECRET=1 modal run -m scripts.modal.modal_sft_4058::prepare --model llama
modal run -m scripts.modal.modal_sft_4058::validate --model llama
```

`prepare` 验证冻结数据、下载固定 revision 的模型、核对权重 SHA-256、完成 12,174 条 token 与 loss mask 检查并提交输入卷。`validate` 用另一个 CPU 容器重读权重和 token 缓存，验证锁定的 Linux 依赖可以导入，并写入准备完成的记录。已经校验的模型可复用。Modal 启动器固定 Python 3.12.16，GPU 容器启用离线模式。

Llama 也可从 [ModelScope 镜像](https://modelscope.cn/models/LLM-Research/Meta-Llama-3.1-8B-Instruct)下载。冻结的镜像清单记录了每个文件的来源版本、SHA-256 和对应的 Hugging Face Git blob。下载后逐文件校验大小和 SHA-256。使用镜像时运行 `SFT_LLAMA_SOURCE=modelscope modal run -m scripts.modal.modal_sft_4058::prepare --model llama`，随后正常运行 `validate`。

## 三个模型的 smoke test

完整 CPU 校验通过后，从 micro batch 1 开始。每个模型用一个最长样本 batch 检查显存和优化器，用后两个代表性 batch 检查续训并测吞吐量。测试最后重载 adapter，生成少量 token。正式训练从原始基座重新初始化。每次 smoke 后刷新账单，再填入下次的剩余免费额度。

```bash
modal run -m scripts.modal.modal_sft_4058::smoke --model qwen --micro-batch 1 --credits "$SFT_FREE_CREDITS"
modal run -m scripts.modal.modal_sft_4058::smoke --model mistral --micro-batch 1 --credits "$SFT_FREE_CREDITS"
modal run -m scripts.modal.modal_sft_4058::smoke --model llama --micro-batch 1 --credits "$SFT_FREE_CREDITS"
modal volume get nlp-4058-output /smoke/qwen/batch-1.json -
```

2026-11-29 的 [GPU smoke 报告](../config/training/4058/modal_gpu_smoke.json)记录了三种模型在 A100 40GB 上的实测结果。共同设置为 micro batch 1、梯度累积 16。每个模型都完成了最长样本更新、保存与续训、adapter 重载和生成检查。

| 模型 | 可训练参数 | 峰值 allocated / reserved（GiB） | smoke 吞吐量（样本/秒） | 据此估算每次训练的 GPU 小时 |
|---|---:|---:|---:|---:|
| Qwen3-8B | 43,646,976 | 20.327 / 25.906 | 1.21 | 2.79 |
| Llama-3.1-8B-Instruct | 41,943,040 | 19.338 / 24.562 | 2.56 | 1.32 |
| Mistral-7B-Instruct-v0.3 | 41,943,040 | 15.278 / 17.312 | 2.58 | 1.31 |

表中总估算为 48.8 GPU 小时，按每次 12,174 条样本曝光计算，需另计加载与保存时间。短测和正式数据的长度分布不同，使用每个正式任务的 `run_summary.json` 记录实际 GPU 时间。三模型九组的全量 [分词记录](../config/training/4058/token_details.json)覆盖 36,522 条序列，记录长度、loss 边界以及可解码示例。

## 断开终端后继续正式训练

首次开训可以一次提交 `overnight`。它先准备并验证三个模型，再用同一个 micro batch 完成三个 GPU smoke test。只有全部通过，且吞吐量估算与现有额度支持一组三条件任务，才提交正式训练。下面默认从 Qwen 的 seed 42 开始。已有且验证通过的缓存、smoke 报告和适配器会被复用。

```bash
SFT_USE_HF_SECRET=1 modal run --detach -m scripts.modal.modal_sft_4058::overnight \
  --model qwen --micro-batch 1 --credits "$SFT_FREE_CREDITS" \
  --git-commit "$(git rev-parse HEAD)"
```

使用 Llama 镜像时，把命令开头的 `SFT_USE_HF_SECRET=1` 换成 `SFT_LLAMA_SOURCE=modelscope`。

确定三个模型共同的 micro batch 后，用 `batch` 提交一组配对条件。它验证三个 smoke 报告，检查当前模型和数据缓存，校验已完成的 adapter，从最后一个完整 checkpoint 续训，并确认免费额度能够覆盖本组剩余任务。`--detach` 后调度也在 Modal 云端执行。第一轮启动 Reduced 和 Enhanced，成功后运行 Original。如果有任务未完成或失败，当前任务结束后停止提交下一轮。

```bash
modal run --detach -m scripts.modal.modal_sft_4058::batch \
  --model qwen --seed 42 --micro-batch 1 --credits "$SFT_FREE_CREDITS" \
  --git-commit "$(git rev-parse HEAD)"
```

如果额度只够配对改写条件，在上面的 `batch` 命令加 `--conditions rewrites`。该批只提交 Reduced 和 Enhanced。可以用 `--conditions original`、`--conditions reduced` 或 `--conditions enhanced` 单独运行一个条件。指定 `--conditions all` 会验证并跳过已有的最终 adapter，再提交缺少的条件。

在正式开训前记录管线的 Git commit。运行配置也会保存实际代码 SHA-256、模型 revision、数据哈希、软件和硬件版本。全部 27 次任务见 `config/training/4058/tasks.json`。优先完成 seed 42 的三组，再开始 43 和 44。每组尽量在同一平台、GPU 型号和软件环境完成。

## 检查状态、导出和续训

```bash
modal app list
modal app logs APP_ID
modal run -m scripts.modal.modal_sft_4058::status
modal volume ls nlp-4058-output /runs/qwen/neutral/seed-42
modal volume get nlp-4058-output /runs/qwen/neutral/seed-42/run_summary.json -
mkdir -p runs/modal-4058-backups
modal volume get nlp-4058-output /runs/qwen/neutral/seed-42 runs/modal-4058-backups
```

要持续将 Qwen 配对的云端结果保存到本地，从已安装 Modal 的 Python 环境运行 `python -m scripts.modal.sync_modal_sft_4058 APP_ID runs/modal-4058-backups --verify-conditions neutral empathy`。程序每分钟读取已提交的文件。应用结束后，它核验六个 checkpoint、最终 adapter 的 SHA-256 和采样顺序，并把结果写入 `backup_verification.json`。

每 127 个 optimizer step 提交一次 checkpoint，相当于半个 epoch。每个 epoch 254 步，末次更新保留 10 条样本，Epoch 3 在第 762 步结束。完整 checkpoint 有 adapter、optimizer、scheduler、RNG、Trainer state、样本进度和完成标记。确认新断点提交后才删除上一断点的 optimizer state。Epoch 3 的 `final_adapter` 单独保存并核验哈希。三个条件都完成后核对采样顺序是否一致。

任务接近按实测速率估算的时间上限时，会在下个 optimizer step 后保存断点并退出。重新运行上面的 `batch` 命令会自动跳过合法的完成结果，并恢复已写入的断点。手动取消前先通过 Volume 确认最近完整 checkpoint，再执行 `modal app stop APP_ID`。强制结束可能留下调度锁。先在 Modal 确认所有对应调用已结束，再清理 `nlp-4058-job-locks` 中 `gpu-controller` 项。

### 正式结果与独立下载

[运行报告](../config/training/4058/seed42_run_status.json)记录全部 27 项任务，包括已验证任务的 GPU 时间、训练步数、损失、峰值显存、六个 checkpoint 和最终 adapter 的 SHA-256。`neutral` 对应 Reduced；`empathy` 对应 Enhanced。`completed` 条目中的 `volume_path` 是 Modal 输出卷内的路径。损失和显存来自训练日志，单任务费用是按记录用时和资源单价计算的估算；账单是工作区层面的实际计量快照。

跨工作区续训时按运行报告的 `workspace` 选择 Modal profile，再读取对应 `volume_path`。Mistral Original seed 42 的第 505 步断点从 `ronghuang14` 迁移至 `ronghuang1997`。两个工作区都使用 A100 SXM4 40GB 和同一冻结模型、分词缓存与锁定软件。迁移时对适配器、优化器、学习率调度器、随机数和采样状态做文件哈希校验。

Mistral Reduced seed 43 从 `ronghuang1997` 的第 47 步迁移到 `reginahuang-ng` 后完成了训练。来源断点和校验记录仍保留在 `interrupted_attempts`，最终产物的位置由该任务的 `workspace`、`volume_path` 和 `integrity` 字段记录。第 47 步的 752 条采样记录已通过恢复检查；最终三个 epoch 的实际样本顺序也与 Original、Enhanced 完全一致。该结果验证了这次 Modal 之间的 CUDA 续训，普通 Linux 主机仍需在目标环境验证。

如果 Mac 空间不足，优先同步配置、指标、采样顺序和 adapter，保留远端完整断点及其哈希清单。先确认新断点已完整提交并校验，再清理同一任务中被替代的本地 `optimizer.pt`；保留所有六个正式 checkpoint 的 adapter 和最终 adapter。待本地空间足够时，按任务表的实际工作区补下缺少的文件，用对应的 `integrity.volume_sha256` 或 `interrupted_attempts[].resume_sha256` 复核。

Transformers 4.57.6 调用 Accelerate 1.12.0 的 `skip_first_batches` 时，新 DataLoader 的 epoch 会重置为零。Modal 续训入口会恢复原 epoch，并将每个采样 batch 与冻结顺序比较后再计算梯度。Mistral Original 的一次偏离尝试已归档，正式续训使用第 505 步的已验证断点。CPU 回归测试覆盖了第二个 epoch 中断后恢复的顺序和最终参数。

确认工作区的免费额度能够覆盖本次运行和 checkpoint 保存后，可用 `single_train` 提交独立的 detached 训练。用同模型同条件的实测耗时估计 `--limit-seconds`。额度只够跑一段时，仍需为模型加载、至少一次优化器更新和完整保存留出时间。训练会在硬限时前 360 秒触发保存。两项并行时分别提交，先确认两项合计预留资源和已占用的 GPU 数量。

```bash
modal run --detach --env main -m scripts.modal.modal_sft_4058::single_train \
  --model qwen --condition neutral --seed 43 \
  --limit-seconds "$SFT_TASK_TIMEOUT_SECONDS" --git-commit "$SFT_TRAINING_COMMIT"
```

已有单卡 Modal 任务运行时，可用 `continue_batch --manifest-path PATH` 让远程 CPU 控制器接续本轮。清单记录同一 seed 的现有 `prior` 调用（模型、条件、`call_id`）和已按实时额度预留的 `jobs`（模型、条件、`limit_seconds`），并注明 `git_commit`。控制器等任意一个现有调用结束并核验远程结果后补位，最多同时运行两项。如果为某项训练预留一次续训，在该项设置 `resume_limit_seconds`，并在提交前把它计入本轮资源预留。控制器仅在时间上限触发且完整断点已保存时提交这次续训。启动时使用 `modal run --detach --env main -m scripts.modal.modal_sft_4058::continue_batch --manifest-path PATH`。启动前核对两个已授权工作区的活跃 GPU 数量。新任务在写入输出目录前失败时最多重试一次，以兼容 GPU 型号分配错误。其他失败会停止提交后续任务，已运行的任务可以完成持久化。

需要在另一台机器补下载时，从报告选出对应的 `volume_path`。把已存在的本地父目录传给 `modal volume get`，它会保留远端目录名，例如 `seed-42`。以下命令示范下载 Qwen Original 的完整记录，下载不需要 GPU。

```bash
export SFT_ROOT=/mnt/persistent/nlp-4058
run_path=runs/qwen/original/seed-42
parent="$SFT_ROOT/$(dirname "$run_path")"
mkdir -p "$parent"
if [ ! -e "$SFT_ROOT/$run_path" ]; then
  modal volume get --env main nlp-4058-output "/$run_path" "$parent" &&
    python -c 'import sys; from pathlib import Path; from src.training.formal_sft_4058 import verify_final_adapter; print(verify_final_adapter(Path(sys.argv[1]))["adapter_sha256"])' \
      "$SFT_ROOT/$run_path"
fi
```

把输出与报告中的 `integrity.adapter_sha256` 比较。每个 `checkpoint-<step>/adapter_model.safetensors` 也应与同一条记录的 `integrity.checkpoints` 匹配。对于中断的任务，保留其整个运行目录和最新完整 checkpoint。已完成任务使用各自的 `final_adapter`；最终权重、优化器文件和私有评测映射不提交 Git。

## 迁移到 Linux A100

复制冻结数据、训练代码和 Linux 依赖锁文件到持久磁盘。先在 CPU 实例准备模型和 token 缓存。每张卡运行一个独立任务，设置 `CUDA_VISIBLE_DEVICES` 只暴露对应 GPU。正式配置使用三个模型均通过测试的同一个 micro batch。

迁移已经开始的任务时，保留完整 `runs/<model>/<condition>/seed-<seed>` 目录及其 `run_config.json`。从 Modal 复制 `/prepared/<model>` 的原始 gzip 缓存文件和报告，以及 `/smoke/<model>/batch-1.json`。缓存的 gzip 字节哈希参与断点校验，即使用同样的数据和 tokenizer 重新压缩也可能得到不同哈希。2026-11-29 从 Modal 导出的三组缓存、权重哈希记录和 smoke 报告保存在本地 `runs/modal-4058-portable/`，包含 `sha256.json`。用原始仓库和固定 revision 在目标平台的 CPU 环境下载权重，并核对每个 shard 的 SHA-256。复制缓存和报告后执行 `validate-cache`，再确认配置里的 Python 版本（这批为 3.12.16）、PyTorch CUDA 构建（12.8）、GPU 名称（`NVIDIA A100-SXM4-40GB`）和库版本与现有 run 匹配。续训校验允许驱动版本不同。

在目标机器的 CPU 阶段校验基座权重时，使用原任务 `run_config.json` 中记录的哈希。`validate-cache` 另外检查权重文件大小和分词缓存哈希。以下示例使用迁移包内 Qwen Reduced 的记录。

```bash
python - "$SFT_ROOT" <<'PY'
from pathlib import Path
import sys

from src.training.formal_sft_4058 import file_digest, read_json, workspace_paths

root = Path(sys.argv[1])
config = read_json(root / "runs/qwen/neutral/seed-42/run_config.json")
snapshot, _ = workspace_paths(root, "qwen")
if snapshot.name != config["revision"]:
    raise SystemExit(f"Unexpected model revision: {snapshot.name}")
for name, expected in config["weights"].items():
    shard = snapshot / name
    if shard.stat().st_size != expected["size"] or file_digest(shard) != expected["sha256"]:
        raise SystemExit(f"Weight verification failed: {name}")
print("All model shards match the original run configuration.")
PY
python -m src.training.formal_sft_4058 validate-cache --model qwen --root "$SFT_ROOT"
```

新 Linux 环境可以先无卡准备三个模型，再为正式启动器准备 smoke 报告。按组织要求登录 Hugging Face 后运行以下命令。

```bash
python3.12 -m venv .venv-4058
source .venv-4058/bin/activate
python -m pip install -r config/requirements/sft-4058-linux.lock.txt
export SFT_ROOT=/mnt/persistent/nlp-4058
for model in qwen llama mistral; do
  python -m src.training.formal_sft_4058 prepare --model "$model" --root "$SFT_ROOT" || exit
done
```

在已准备好持久盘的 A100 实例上验证三模型，再执行双卡启动器。

```bash
for model in qwen llama mistral; do
  CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 python -m src.training.formal_sft_4058 smoke \
    --model "$model" --root "$SFT_ROOT" --micro-batch 1 || exit
done
bash scripts/run_seed42_sft_4058.sh "$SFT_ROOT"
```

双卡跑完 seed 42 的 9 次训练可用 `bash scripts/run_seed42_sft_4058.sh "$SFT_ROOT"`。启动器从 Qwen 配对开始，第二轮并行跑 Qwen Original 和 Llama Reduced，完成各模型后核对三组采样顺序。Qwen 评测推理由独立流程交接。启动器已验证调用顺序，普通 Linux 双卡尚待实测。

有完整断点时，用下面的 Linux 续训入口替换 `train --resume`。它使用与 Modal 相同的采样保护：先用冻结的 CPU 报告比对完整采样顺序和已处理前缀，再为恢复后的每个 batch 核对样本 ID。`--root` 必须指向可持久化目录。训练恢复已通过 CPU 回归测试，目标 Linux A100 上的 CUDA 恢复仍需实测。

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m src.training.resume_sft_4058_linux --root "$SFT_ROOT" \
  --model qwen --condition original --seed 43
```

第三个条件成功后运行 `python -m src.training.formal_sft_4058 verify-group --model qwen --seed 43 --root "$SFT_ROOT"`。用 `python -m src.training.report_sft_4058_runs --root "$SFT_ROOT"` 查看 27 项任务的记录状态、断点、完成时间和已记录的 GPU 时长。正式评测用相同底模 revision 和模板，从 `final_adapter` 读取适配器，Base 直接用同一基座。正式评测开始前另行确认评测数据和生成参数。

如果使用此前已校验的 Modal 缓存、相同的锁定环境及现有 smoke 报告，复制相应目录并执行 `validate-cache` 后可以直接运行缺少的条件。无需重复下载、重做分词或重跑 smoke。例如，下列命令只用于此前从未启动的 Mistral Enhanced seed 42：

```bash
python -m src.training.formal_sft_4058 validate-cache --root "$SFT_ROOT" --model mistral
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python -m src.training.formal_sft_4058 train --root "$SFT_ROOT" \
  --model mistral --condition empathy --seed 42 --micro-batch 1
```

如果这个条件已有完整中断断点，使用上述 Linux 续训入口；如果已有 `run_summary.json`，先校验最终权重并跳过这项训练。保持单任务单张 A100 40GB，按 seed 42、43、44 的顺序补齐每个模型的三个条件。

## 首批结果与验收记录

2026-11-29，Modal 上的 Qwen seed 42 Reduced 和 Enhanced 各完成 3 个 epoch、762 个优化器步和 12,174 次样本曝光。六个 checkpoint 和最终 Epoch 3 adapter 都已同步到本地。各 epoch 实际样本顺序与冻结数据的 CPU 采样验证一致。详细配置、loss、显存、adapter 哈希和实际训练步数见本地 `runs/modal-4058-qwen-seed42/formal-run-verification.json`。该批在开训时记录了训练方案的 Git 提交，实际执行代码由同目录 `launch_source/provenance.json` 的 SHA-256 标识。

GitHub 上的 [冻结数据提交](https://github.com/mzampieri19/NLP_Project_Group/commit/e9e373e314225f7c773006f861f6b8a6230b87f2) 确定了三个条件的数据。下一次 [CI 修复](https://github.com/mzampieri19/NLP_Project_Group/commit/ed56b7ed045a0d569781afcd1265bc4ed7bb3592) 给 `MANIFEST.json` 补了末尾换行。三个训练文件自冻结提交起与远程 `main` 逐字节一致。两次训练的清单 SHA-256 都是 `a8d0f9c8665399a1487d44c0928e9a666e30a7ef18792b14dff731f572388b50`，且实际使用的两个分词缓存都匹配各自的运行记录和冻结文件的 4,058 个样本 ID。

| 条件 | 实测 GPU 小时 | 峰值 allocated / reserved（GiB） | 任务费用估算 |
|---|---:|---:|---:|
| Reduced | 1.625 | 20.645 / 31.734 | $3.67 |
| Enhanced | 1.673 | 20.646 / 31.783 | $3.78 |

费用按各任务的实际运行时间和资源单价估算。27 项任务的云端记录保存在本地同目录的 `cloud-task-report.json`，其中 2 项完成、23 项待运行，2 项早期 Llama 尝试中断且未产生可续训断点。Qwen Original 仍待运行。

第 127 步的迁移包已从新目录解包并校验，随后在 macOS ARM CPU 上使用真实 checkpoint 恢复了 Qwen LoRA 参数对应的 optimizer、scheduler 和 CPU 随机状态，并用合成梯度将 optimizer 从第 127 步推进到第 128 步。证据在同目录的 `portable-cpu-restore-verification.json`。在另一台 Linux A100 上验证 CUDA 随机状态和实际训练续跑仍需可使用的目标主机。已完成的 Qwen 两组可直接使用最终 Epoch 3 adapter。
