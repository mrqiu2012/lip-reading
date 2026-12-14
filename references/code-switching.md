# 普通话与英语混说

同一句内可以多次切换语言。先独立记下可见发音数与可疑边界，再解码。不要从视频来源、人名或现成台词推断内容。以下命令沿用 SKILL.md 中的 helper 和 video。示例切点只演示参数，使用时按实际停顿调整。

```sh
python3 "$helper" "$video" --motion-only
python3 "$helper" "$video" --language zh-en
python3 "$helper" "$video" --language zh-en --mixed-backend dual --cuts 2.5 6.4
```

## 如何选模型

- 默认先尝试已配置的 CoCoVSR。没有配置或联合解码失败时，`fallback` 说明原因，再分别调用普通话 CNVSRC 与英语 Auto-AVSR。两路共用同一组视频帧、对齐方法和切点。无需安装 CoCoVSR 即可用这条路径。
- `--mixed-backend dual` 直接运行两路单语模型。缺少某一路会输出 `unavailable`，两路都未能解码时输出 `visual_only`。不能把单路结果当成混说验证。
- `--mixed-backend cocovsr` 只运行联合模型，无法运行时明确报错。适合验证环境和独立比较。语言标签 `zh-en` 和 `en-zh` 给联合模型不同的语言提示顺序，不指定切换时刻。在 dual 模式下两者等效。
- `--ctc-dir` 显式选择自备的单个兼容 CTC 模型，会覆盖语言路由。不要把 CoCoVSR 的 PyTorch 权重传给这个参数。

## 可选的 CoCoVSR 接口（实验性）

接口依据 [CoCoVSR 源码](https://github.com/ewha-mmai/CoCoVSR/tree/0b7e731df829294886a7aa233cb910640c443fd6) 的共享适配器配置实现。上游不随 Git 仓库分发完整模型。需要自行取得可信且相互匹配的权重和分词器，按上游许可使用。尚未用完整权重验证端到端识别效果。

在盲测前准备好本地依赖。基础运行环境负责跟踪。联合模型可以使用单独的 Python 解释器，需装好上游 requirements.txt 所列依赖。COCOVSR_HOME 指向可信的本地上游源码根目录，所需布局如下。

```text
src/inference/inference.py
checkpoints/model.pth
checkpoints/feature_extractor.pth
checkpoints/decoder_lora_best.pt
checkpoints/multilingual/     # 完整的上游分词器，含 vocab.json、merges.txt 等
```

```sh
export COCOVSR_HOME="/path/to/CoCoVSR"
export COCOVSR_PYTHON="/path/to/compatible/venv/bin/python"
export COCOVSR_DEVICE=cpu
python3 "$helper" "$video" --language zh-en --mixed-backend cocovsr
```

也可用 `--cocovsr-home` 指定目录。默认使用基础环境的解释器和 CPU，可按环境设置 `COCOVSR_DEVICE=cuda:0`。联合接口通过内存管道传递每秒 25 帧、96×96 的灰度嘴部画面，按上游的灰度数据处理方式复制成三个通道。无需提供带参考答案的 CSV。模型启动日志走标准错误，标准输出为 JSON Lines。盲测期间不要下载模型或上传片段。

## 读结果

1. `motion` 给出运动峰值。先估发音数。混合模式一次最多 20 秒，长片分窗并在接缝两侧保留重复画面。未指定切点时按整窗比较。要看切换附近的局部证据，用相同的 `--cuts` 或调整 `--start` 和 `--duration` 复核。
2. `counts` 先于文本。联合结果中 hanzi、words、numbers 分别是汉字数、拉丁字母词数和数字串数。数字串要按实际发音另外核对。dual 分别给两路整窗与分段长度，不能相加。
3. `backend=cocovsr` 的 `segment` 与 `whole` 各含原画和镜像的候选文本，只有窗口时间。需要定位词位时查看 dual 的 `positions`。中文按字符事件看，英文合并子词后核对。不要假定镜像一致就等于正确。
4. 按时间对齐各段证据，去掉重叠窗口造成的重复，保留说话人真实的重复。候选句必须能解释可见发音节奏。原画、镜像与不同窗口互相矛盾时，降低置信度或保留空位。

[CSLR](https://github.com/cslr-lipreading/CSLR) 是中英文混合唇读数据集与评测基准。[CoCoVSR 论文](https://www.isca-archive.org/interspeech_2026/joo26_interspeech.html) 的基准结果不能代替当前视频的独立核对。
