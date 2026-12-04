# ReHarness

ReHarness 让做题的 agent 在一道题结束后写下经验，给后面的题使用。当新题提供了新的证据，它也可以回头修改以前的经验。这里实现了论文 *Recurrent Harness for Agentic Continual Learning* 在 CL-Bench 上的决策、检索和学习流程。[论文](https://arxiv.org/abs/2610.12668)

## 从一道题读懂代码

以数据库查询为例，第一道题从空记忆开始。agent 每轮提交一条动作，环境返回查询结果。题目结束后，程序保存完整轨迹，再写下第一条反思。第二道题开始时，agent 用新题的题面检索历史反思，之后每轮决策都能读到取回的经验。

1. **怎么做题？** 从 `respond()` 开始读。它在每道题的第一轮检索记忆，然后将记忆和当前对话交给决策模型。`observe()` 收下每步反馈，在题目结束时调用 `_learn()`。[system.py](src/systems/reharness/system.py)
2. **经验怎么更新？** 看 `_learn()` 中的两步。首先，`_revise()` 同时读旧题原文和本题轨迹，用本题反馈修订旧反思。接着，`_reflect()` 用修订后的反思作参考，为本题写一条新经验。这两个方法以及学习端的生成预算、超长压缩逻辑都在同一文件。[learner.py](src/systems/reharness/learner.py)
3. **以后如何查原文？** 每道题结束后，`Trajectory` 把题面、动作、观察和最终反馈写入 Markdown。学习端可以把后续步骤中重复的题面简写成“与上一步相同”或只列出变化行。原文、SQL 和返回结果都能逐步核对。[trajectory_archive.py](src/systems/reharness/trajectory_archive.py)

## 安装与验证

需要 Git、uv 和 Python 3.13。以下命令从同一个父目录开始。CL-Bench 提供任务、评分和命令行，Hermit 提供检索、反思提示词和回复解析。

```sh
git clone https://github.com/tzm224/ReHarness.git
git clone https://github.com/pgasawa/continual-learning-bench.git clbench
git -C clbench checkout --detach 5f8c50eb1e84b2eda2ef4faff757dfc812a0ea26
git clone https://github.com/Infini-AI-Lab/hermit.git
git -C hermit checkout --detach 84afde7ea480701dd6758b347fd34c6f9682dd77

cp -R ReHarness/src/systems/reharness clbench/src/systems/
cp ReHarness/tests/test_*.py clbench/tests/
cd clbench
export REHARNESS_HERMIT_ROOT="$(cd ../hermit && pwd)"
uv sync --locked --extra poker --python 3.13
```

在同一终端运行下面的命令。`clbench list` 应列出 `reharness`。第二条命令验证扑克任务能载入这个系统。功能测试用模拟的模型回复，覆盖写反思、修订、归档和题面简写，可以直接运行。

```sh
.venv/bin/clbench list
.venv/bin/clbench run exploitable_poker --schedule quick_test --system reharness --runs 1 --dry-run
.venv/bin/python -m pytest -q tests/test_reharness_learner.py tests/test_trajectory_archive.py
```

## 运行一个任务

在当前终端配置 `DEEPSEEK_API_KEY`（决策与学习）和 `SILICONFLOW_API_KEY`（向量检索），然后运行 CL-Bench 自带的扑克短任务。该命令会调用模型服务。

```sh
.venv/bin/clbench run exploitable_poker --schedule quick_test --system reharness --runs 1
```

默认模型为 `deepseek/deepseek-flash`，检索使用 `Qwen/Qwen3-Embedding-8B`，每题最多取回 5 条记忆。可以通过 CL-Bench 的 `--system-params` 传入 JSON 对象，例如 `'{"k":3,"max_reflection_chars":4000}'`。

- `max_tokens` 和 `learner_overflow_max_tokens` 控制学习端首次生成和截断重试的预算，默认分别为 131072 和 262144 token。
- `max_reflection_chars` 控制每条入库反思的正文长度，默认 6000 字符。草稿过长时由同一模型压缩。压缩仍不合格时保留旧反思，写新反思时跳过本次入库。
- `learner_prompt_view` 默认 `auto`，按预计输入 token 数选择全文或题面简写。`log_dir` 指定学习记录目录，每次运行的原文在其子目录 `trajectories/` 中。省略 `log_dir` 时，原文保存在当前目录下的 `runs/reharness-trajectories/<运行标识>/trajectories/`。
- `mode` 默认为 `reharness`。可选 `no_revision`（跳过旧反思修订）、`no_demonstrations`（写新反思时省略范例）、`topk_raw`（检索历史轨迹）、`full_raw`（读取全部历史轨迹）。

CL-Bench 的评分反馈和模型用量适配集中在运行时模块。[clbench_runtime.py](src/systems/reharness/clbench_runtime.py) · [第三方来源](THIRD_PARTY.md)
