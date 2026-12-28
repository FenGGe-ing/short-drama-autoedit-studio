# 桌面运行环境

工作台面向 Windows x64。只做前端开发或运行独立单元测试时，参见[首页](../README.md)。下列目录均相对于工作台根目录。

## 运行组件

| 目录 | 公测包中的用途 |
| --- | --- |
| `runtime/python/` | Python 3.12、pywebview、Python.NET、PyTorch 及 GPU 依赖。[桌面环境版本](components/desktop-packages.txt) |
| `autoedit/asr/python/` | 语音识别、字词对齐、人声检测与音频处理，和桌面环境共享 PyTorch。[语音环境版本](components/speech-packages.txt) |
| `runtime/` | FFmpeg、FFprobe 以及 WebView2 离线安装程序 |
| `autoedit/qwen4/runtime/` | llama.cpp b12973，Windows CUDA 12.4 构建。[推理程序](https://github.com/ggml-org/llama.cpp/releases/download/b12973/llama-b12973-bin-win-cuda-12.4-x64.zip) 和 [CUDA 依赖](https://github.com/ggml-org/llama.cpp/releases/download/b12973/cudart-llama-bin-win-cuda-12.4-x64.zip) |
| `autoedit/qwen4/models/`、`autoedit/asr/models/`、`autoedit/models/` | [模型、词表及配置文件](MODELS.md) |

依赖版本表从交付清单提取。便携版有共享的 DLL、独立解释器和经过裁剪的包，仅按版本表安装 Python 包无法复现完整环境。打包所用的 `模型实验/qwen4-profile.json` 使用相对路径，运行时配置见 [profile.json](components/autoedit/qwen4/profile.json)。

## 在已有完整包上验证源码

1. 在仓库之外准备 v0.4.1-rc.14 公测完整包的干净副本，按[升级步骤](../使用说明.md)将 rc.20 累计增量包合并到副本中。保留原件。避免使用含个人 API、任务和历史记录的工作目录。
2. 按首页步骤构建前端。将生成的 `ui_dist/`、`engine/`、`subtitle_kit/app/` 和 `edit_job.py` 合并到副本中的同名位置。将 `界面.py` 复制为副本根目录中的 `edit_ui.py`。保留副本中未随源码发布的资源。
3. 在副本根目录执行下方命令。第一条检查依赖与入口资源，第二条用隐藏窗口验证 WebView2 与宿主通信。两项检查均不连接 Resolve。正常返回后可用副本中的启动器打开工作台。

```powershell
.\runtime\python\python.exe -I -B -X utf8 .\edit_ui.py --check-startup
.\runtime\python\python.exe -I -B -X utf8 .\edit_ui.py --check-ui
```

已安装的 rc.20 也可用 `自动剪辑.exe --check` 和 `自动剪辑.exe --check-ui`。自检会比对入口引用的资源和主要文件校验清单。若对前端做了开发修改，请用首页的浏览器预览验证改动。核对原包时使用与清单匹配的完整副本。预编译的 `runtime/AutoEditWinComp.dll` 由 [wuc_build.py](../benchmarks/wuc_build.py) 从宿主内的 C# 源码生成。构建或按需编译需要 Windows 的 .NET Framework x64 编译器及相关 Windows 元数据。

写入时间线需要安装并打开 DaVinci Resolve Studio，开启本地外部脚本访问。建议先在独立测试工程中核对字幕、媒体引用和混音。查看[共享时间线目录和提交检查](changes/rc20-workbench.md)。

## 定向复测

在仓库根目录运行以下命令可分别检查三个版本新增的 Python 测试。测试通过 `subtitle_kit/app/` 加载仓库内的字幕源码。需要用 FFmpeg 实际解码时，将 `AUTOEDIT_TEST_RUNTIME` 设为含 `ffmpeg.exe`、`ffprobe.exe` 的运行组件目录。未设置时，相关测试会检查仓库根下的 `runtime/`。

```powershell
python -B -X utf8 -m unittest discover -s tests -p "test_*rc18*.py"
python -B -X utf8 -m unittest discover -s tests -p "test_*rc19*.py"
python -B -X utf8 -m unittest discover -s tests -p "test_*rc20*.py"
```

需要按测试安装 NumPy、SciPy、Pillow 和 zstandard 等依赖，版本见上方两份清单。Windows 桥接测试会用同一解释器以 `-I` 启动子进程，Python.NET 应安装在该环境中。仅在父进程中临时修改 `sys.path` 不会让子进程获得这个模块。上述三条命令只选文件名中带对应版本的测试。此次合并复测还包含已有的模型、推理、配乐、界面、画面和 WebView2 回归。

在 `frontend/` 中安装依赖后，可运行以下前端测试。

```powershell
node --test tests/scoreResults031.test.cjs tests/workspaceAsyncRc5.test.cjs tests/taskActivityRc20.test.cjs tests/workspaceCatalogRc20.test.cjs tests/workspaceRecoveryRc20.test.cjs
```

## 未随源码发布的资源

- 原生字幕时间线模板、字体二进制和片尾视频需自行准备匹配版本。资源清单和校验值见 [bundled/manifest.json](../engine/resolve_components/assets/bundled/manifest.json)。缺失这些文件时，依赖它们的流程无法通过资源检查。
- 音乐、精选音效录音和虚拟库数据库不随源码提供。[精选规则](../engine/sfx_favorites_v1.json) 使用文件指纹识别录音，只有清单不能产生音效。配乐可关联自己的音乐目录。
- `benchmarks/` 保留原有打包与核验流程，依赖本地便携基准、构建前资源、分类记录和已授权音效。清单只记录文件特征，不含相应资源本体。源码仓库无法单独生成与公测包完全一致的免安装目录。

配乐测试需要 NumPy 和 SciPy，版本见[语音环境依赖](components/speech-packages.txt)。运行完整的 `tests/test_v030_release.py` 还需要历史归档 `benchmarks/baselines/v0.3.0.json` 和发布前的原始模板资源。这些文件未随公开源码提供。

模型及第三方资源各自遵循对应许可。请勿将个人配置、素材或密钥加入公开提交。
