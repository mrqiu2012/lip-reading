# 多语言唇语盲读 · Lip Reading

一个用于 Codex 的技能。给它一段无声视频，它会先估计发音节奏和词数，再标出有口型依据的字词，最后根据上下文提出候选原话。看不清的位置保留 `□`，方便逐段核对。

> 用 $lip-reading 盲读我提供的无声视频。不要联网搜原文。先估计发音和词数，再标出能确认的内容，最后给出最可能的整句，并标注哪些词是推测。

## 能做什么

| 任务 | 方法 |
| --- | --- |
| 画面检查 | 仅解码视频轨，跟踪嘴部运动，检查停顿、遮挡和跟踪丢失 |
| 普通话 | CNVSRC 2025，比较 CTC 直接解码与联合解码 |
| 英语 | Auto-AVSR LRS3 ONNX，比较原画、水平镜像和分段结果 |
| 其他语言或混合语言 | 先看发音动作，分段选择适用的模型或工具。可接入兼容的视觉 CTC 模型 |

语言标签不设白名单。仓库提供普通话和英语的推理接口。其他语言需要匹配的模型。`auto` 只提取口型线索，不能自动鉴定语种。外部权重、测试视频和参考答案均不随仓库分发。

## 安装技能

将本仓库放到 Codex 技能目录下的 `lip-reading` 文件夹。若已有同名技能，先检查本地修改。以下命令适用于首次安装。

```sh
git clone https://github.com/mrqiu2012/lip-reading.git "${CODEX_HOME:-$HOME/.codex}/skills/lip-reading"
```

新会话中用 `$lip-reading` 调用。技能说明见 [SKILL.md](SKILL.md)。以下配置用于运行附带的本地分析脚本。仅在准备依赖时联网，盲测时无需联网。

## 配置本地运行环境

示例适用于 macOS 或 Linux，使用 Python 3.11、FFmpeg、curl 和 tar。先确认 FFmpeg 在 PATH 中。默认运行目录为 `~/.local/share/lip-reading`，可通过 `CNVSRC_HOME` 或 `--runtime` 指定其他位置。

### 1. 基础环境

```sh
export CNVSRC_HOME="${CNVSRC_HOME:-$HOME/.local/share/lip-reading}"
skill="${CODEX_HOME:-$HOME/.codex}/skills/lip-reading"
rt="$CNVSRC_HOME"
mkdir -p "$rt/vendor/preparation" "$rt/模型/en" "$rt/.cache"
python3.11 -m venv "$rt/.venv"
"$rt/.venv/bin/python" -m pip install -r "$skill/requirements.txt"
rev=e5c4454016ba4eef9e586e77dd58e8981bb5c3e1
curl -fL "https://raw.githubusercontent.com/liu12366262626/CNVSRC2025/$rev/VSR/preparation/20words_mean_face.npy" -o "$rt/vendor/preparation/20words_mean_face.npy"
```

以上步骤完成后可以运行 `--motion-only`。如需文字候选，在同一个终端按需配置下面的模型。

### 2. 英语模型

[Auto-AVSR LRS3 INT8 ONNX 模型卡](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx)注明权重限研究和非商业使用。请先核对使用条件。

```sh
en=https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main
curl -fL "$en/tokens.json" -o "$rt/模型/en/tokens.json"
curl -fL "$en/lipread_ctc.int8.onnx" -o "$rt/模型/en/lipread_ctc.int8.onnx"
```

### 3. 普通话模型

使用 [CNVSRC 2025 官方基线](https://github.com/liu12366262626/CNVSRC2025/tree/main/VSR)及[微调权重](https://huggingface.co/ReflectionL/CNVSRC2025Baseline)。按上游说明核对许可和使用条件。此处只提取推理所需的文件。

```sh
"$rt/.venv/bin/python" -m pip install "torch==2.8.0"
curl -fL "https://codeload.github.com/liu12366262626/CNVSRC2025/tar.gz/$rev" |
  tar -xz -C "$rt/vendor" --strip-components=2 \
    "CNVSRC2025-$rev/VSR/espnet" "CNVSRC2025-$rev/VSR/LICENSE" \
    "CNVSRC2025-$rev/VSR/datamodule/char_units.txt" \
    "CNVSRC2025-$rev/VSR/conf/test_cnvsrc-single.yaml"
curl -fL "https://huggingface.co/ReflectionL/CNVSRC2025Baseline/resolve/main/model_avg_cncvs_2_3_cnvsrc.pth" -o "$rt/模型/model.pth"
```

### 4. 运行与核对

将视频路径替换成自己的文件。下列命令分别提取动作、按英语解码、按普通话解码。

```sh
video="/path/to/clip.mp4"
helper="$skill/scripts/read_lips.py"
python3 "$helper" "$video" --motion-only
python3 "$helper" "$video" --language en
python3 "$helper" "$video" --language zh
```

脚本输出 JSON Lines，依次给出运动信息、长度候选、字词位置和整段预测。最后一步语境补全由使用技能的助手完成。英语单次最多 20 秒，普通话最多 30 秒。长片用 `--start` 和 `--duration` 划窗，多人画面用 `--crop W:H:X:Y` 指定一张脸。

## 如何做盲测

使用有权处理的视频。用中性文件名，裁去画面中的字幕及标题。不要让盲读会话接触原声、参考文本或过去的预测。先保存独立候选，再单独对照原声。相同口型可能对应多个发音，语境补全也可能引入错误。不要把未经核实的猜读当作当事人的直接引语。

## 模型文件校验

以下是开发时使用的文件 SHA-256。若上游更新，请先核对新版本。

| 文件 | SHA-256 |
| --- | --- |
| `模型/en/lipread_ctc.int8.onnx` | `da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b` |
| `模型/en/tokens.json` | `97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c` |
| `模型/model.pth` | `577cd9558eea111683a406bc25d69c7161cdb79534c2273fc0d0f044c356231c` |
