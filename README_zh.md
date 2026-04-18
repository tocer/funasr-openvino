# FunASR OpenVINO 运行时

[English](README.md)

基于 [OpenVINO](https://docs.openvino.ai/) 的 [FunASR](https://github.com/modelscope/funasr) 语音识别推理运行时，支持 Intel GPU 加速。

## 特性

- **多模型支持**: Paraformer、SenseVoice、VAD (FSMN)、标点 (CT-Transformer)
- **Intel GPU 加速**: 自动 reshape + 重编译，适配动态 shape
- **量化推理**: 通过 OpenVINO 支持 INT8 量化模型
- **即插即用**: API 兼容 `funasr-onnx`

## 安装

```bash
pip install -e .
```

### 依赖

- Python >= 3.8
- OpenVINO >= 2024.0.0
- librosa, scipy, numpy, kaldi-native-fbank, PyYAML, jieba, sentencepiece

## 快速开始

### SenseVoice（推荐用于 GPU 加速）

```python
from funasr_openvino import SenseVoiceSmall

# CPU 推理
model = SenseVoiceSmall("iic/SenseVoiceSmall-onnx", quantize=True)
result = model("test.wav")

# Intel GPU 推理（自动 reshape 动态 shape）
model = SenseVoiceSmall("iic/SenseVoiceSmall-onnx", quantize=True, device_id="0")
result = model("test.wav")
```

### Paraformer

```python
from funasr_openvino import Paraformer

model = Paraformer(
    "damo/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-onnx",
    quantize=True,
)
result = model("test.wav")
```

### VAD + 标点

```python
from funasr_openvino import Fsmn_vad, CT_Transformer

vad = Fsmn_vad("damo/speech_fsmn_vad_zh-cn-16k-common-onnx", quantize=True)
punc = CT_Transformer("damo/punc_ct-transformer_cn-en-common-vocab471067-large-onnx", quantize=True)
```

## 设备选项

| `device_id` | 设备 |
|---|---|
| `"-1"`（默认） | CPU |
| `"0"` | Intel GPU |
| `"GPU"` | Intel GPU |
| `"NPU"` | Intel NPU |
| `"AUTO"` | 自动选择 |

## GPU Reshape 机制

SenseVoice 在 Intel GPU 上自动处理动态 shape：

1. 首次推理时，模型自动 reshape 为实际输入 shape
2. 后续相同长度音频的推理直接复用已编译的模型
3. 音频长度变化时，自动 reshape 并重编译

此机制规避了 Paraformer 在 GPU 上因 Loop 算子 i64/i32 类型不匹配导致的编译失败问题。

### 兼容性矩阵

| 模型 | 设备 | Shape | 状态 |
|------|------|-------|------|
| SenseVoice FP32 | GPU | 固定 | 成功（~7.9x 加速） |
| SenseVoice INT8 | GPU | 固定 | 成功 |
| SenseVoice INT8 | GPU | 动态 | 自动 reshape |
| Paraformer INT8 | GPU | 动态/固定 | 失败（Loop i64/i32 不兼容） |

## 项目结构

```
funasr_openvino/
  __init__.py               # 公共 API
  session.py                # OpenVINO 推理会话（含 reshape 支持）
  sensevoice_bin.py         # SenseVoice 模型
  paraformer_bin.py         # Paraformer / ContextualParaformer / SeacoParaformer
  paraformer_online_bin.py  # 流式 Paraformer
  vad_bin.py                # VAD (FSMN) 离线 & 在线
  punc_bin.py               # 标点 (CT-Transformer)
  utils/                    # 共享工具
    frontend.py             # 音频前端（fbank, LFR, CMVN）
    e2e_vad.py              # E2E VAD 后处理
    utils.py                # 分词器、辅助函数
    ...
```

## 致谢

- [FunASR](https://github.com/modelscope/funasr) - 阿里达摩院语音团队
- [OpenVINO](https://docs.openvino.ai/) - Intel 开源推理优化工具包

## 许可证

MIT
