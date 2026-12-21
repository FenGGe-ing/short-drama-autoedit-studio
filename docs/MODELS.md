# 模型下载

下表按完整工作台的相对路径列出文件。请按目标目录存放，保留文件名。两套语音模型都需要配套配置和词表。人声检测文件下载后需改名为 `music-vocals.onnx`。

6 个权重合计 26.15 GiB。链接固定到与公测包匹配的版本。校验值取自该包的文件清单，也可读取 [models.json](models.json)。

## 剪辑决策与视觉投影

目标目录 `autoedit/qwen4/models/`

| 下载文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| [Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf) | 11,876,524,128 | `514843cfeff9b3d621db01b91ede4607b8796b2a3ad84a22120914bbc1cfa295` |
| [Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf) | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| [mmproj-F16.gguf](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/93903a4ac761af2b3f55e5f42e42a5264031f542/mmproj-F16.gguf) | 899,283,200 | `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6` |

## 语音识别

目标目录 `autoedit/asr/models/Qwen3-ASR-0.6B/`

| 下载文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| [model.safetensors](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/model.safetensors) | 1,876,091,704 | `79d6cbd4c98c7bbffe9db2edac07f56cd6637d0d5944b27f6c2b8353840323ea` |
| [vocab.json](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/vocab.json) | 2,776,833 | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` |
| [merges.txt](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/merges.txt) | 1,671,853 | `8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5` |
| [README.md](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/README.md) | 57,456 | `5058416891bc47a2051557765997e8c42f8eb78a0e33c3e775bd17d4b0ba4d50` |
| [tokenizer_config.json](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/tokenizer_config.json) | 12,487 | `4942d005604266809309cabc9f4e9cb89ce855d59b14681fdc0e1cc62ea26c4c` |
| [config.json](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/config.json) | 6,193 | `76d3ae4601ce939830b2517f4a6cadb86cc51316c3900af6b020b051c21a478c` |
| [chat_template.json](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/chat_template.json) | 1,161 | `75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff` |
| [preprocessor_config.json](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/preprocessor_config.json) | 330 | `45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d` |
| [generation_config.json](https://huggingface.co/Qwen/Qwen3-ASR-0.6B/resolve/5eb144179a02acc5e5ba31e748d22b0cf3e303b0/generation_config.json) | 142 | `1da527824d81e07118facff437e03f2e24a23311e3bdeb2368973fe77e5f275c` |

## 字词对齐

目标目录 `autoedit/asr/models/Qwen3-ForcedAligner-0.6B/`

| 下载文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| [model.safetensors](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/resolve/c7cbfc2048c462b0d63a45797104fc9db3ad62b7/model.safetensors) | 1,835,544,544 | `47831d0e82f96b20e9034dba01a075ee06436654719f6a68289e49f1b65ce0e7` |
| [vocab.json](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/resolve/c7cbfc2048c462b0d63a45797104fc9db3ad62b7/vocab.json) | 2,776,833 | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` |
| [merges.txt](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/resolve/c7cbfc2048c462b0d63a45797104fc9db3ad62b7/merges.txt) | 1,671,853 | `8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5` |
| [README.md](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/resolve/c7cbfc2048c462b0d63a45797104fc9db3ad62b7/README.md) | 57,456 | `5058416891bc47a2051557765997e8c42f8eb78a0e33c3e775bd17d4b0ba4d50` |
| [tokenizer_config.json](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/resolve/c7cbfc2048c462b0d63a45797104fc9db3ad62b7/tokenizer_config.json) | 12,666 | `3ab80063f8511deb9566e6ad438d17b7a6277fcffd52d92854112f19d36bd81c` |
| [config.json](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/resolve/c7cbfc2048c462b0d63a45797104fc9db3ad62b7/config.json) | 5,982 | `d616c65d46c4b90bdc651b0a0963ea932732241140f337f9bb6b0335a9c8ef09` |
| [chat_template.json](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/resolve/c7cbfc2048c462b0d63a45797104fc9db3ad62b7/chat_template.json) | 1,161 | `75a8cfca24f00de72d796fbfed6858fc9614ef3dabd8696684cc3bc03a9c58ff` |
| [preprocessor_config.json](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/resolve/c7cbfc2048c462b0d63a45797104fc9db3ad62b7/preprocessor_config.json) | 330 | `45e120a4eda2c20c5d7f2ea9354e63536bf35e27aa573fb7cdf78017b378770d` |
| [generation_config.json](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B/resolve/c7cbfc2048c462b0d63a45797104fc9db3ad62b7/generation_config.json) | 115 | `948d089b23bca1d214e768d59c4438365665f52ec6d33678f4062206b3fbbb8c` |

## 配乐人声检测

目标目录 `autoedit/models/`

| 下载文件 | 字节数 | SHA-256 |
| --- | ---: | --- |
| [Kim_Vocal_2.onnx](https://huggingface.co/seanghay/uvr_models/resolve/6f4fc0cfb0717c9033ffed12471a53008f145b20/Kim_Vocal_2.onnx) | 66,759,214 | `ce74ef3b6a6024ce44211a07be9cf8bc6d87728cc852a68ab34eb8e58cde9c8b` |

## 校验下载文件

在 PowerShell 中将路径替换为本地文件，核对输出是否与表内对应行一致。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath ".\autoedit\models\music-vocals.onnx"
```

模型及其配套文件遵循各上游项目的许可和使用条件。
