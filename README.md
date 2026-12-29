# Short Drama AutoEdit Studio

面向 DaVinci Resolve Studio 的 Windows 短剧自动剪辑工作台。输入剧本和按集整理的素材，工作台会比对对白、筛选镜头、编排字幕与声音，并把剪辑结果写入可继续编辑的时间线。

**源码包含 v0.4.1-rc.20 之后的修复，尚未定版。** [详细更新记录](CHANGELOG.md) · [模型下载与校验](docs/MODELS.md) · [运行环境](docs/RUNTIME.md) · [rc.20 使用说明与升级步骤](使用说明.md)

## 近期更新

[rc.20 之后的两批修复（01–11）](docs/changes/after-rc20.md)改进了累计增量校验、虚拟素材库分类、字幕与尾帧写入保护，以及连读切点、短字和缺句复核。看到「保存结果待人工确认」时，请先在原工程核对，**不要重复写入**。本次还修复了 Windows 下校验异常时 SQLite 文件被占用的问题。两批修复均通过离线源码验收，未做实机验证，不提供新安装包。

[后续累计增量](docs/CUMULATIVE.md)以 v0.4.0 应用 rc.14 **累计增量包**后的状态为起点。下表中的 rc.15–20 则以 rc.14 **公测完整包**为基准。两种起点不能混用。点击版本查看问题来源、实现步骤和实测限制，也可以按[文件清单](docs/changes/source-map.md)追溯历史改动。

| 版本 | 变化 |
| --- | --- |
| [rc.20](docs/changes/rc20.md) | 隔离语音识别进程，减少连续多集的内存占用，修正短字显示和连读切点。[工作台](docs/changes/rc20-workbench.md)共用时间线目录，按需读取音轨，增加启动自检与跨窗口提交保护。 |
| [rc.19](docs/changes/rc19.md) | 独立生成字幕时保留说话人边界，复查异常字时码。自动选中 A1 且有剧本时可核对空档里的 A2 同期声，无法安全写入时保留整集审校稿。 |
| [rc.18](docs/changes/rc18.md) | 同一乐段因对白避让而拆开的片段可合为一条，在原曲上写入可编辑音量点。限已核实的 Resolve 21.1 和 25 帧时钟，真实换曲保留交叉淡化。 |
| [rc.17](docs/changes/rc17.md) | 本地 Qwen4 根据可用显存分配缓存，持续掉速时在两次判断之间调整。长请求会根据推理进度延长等待时间，保留超时和取消保护。 |
| [rc.16](docs/changes/rc16.md) | 按对白和乐段动态调整配乐音量，用可编辑的片段增益和交叉淡化衔接。检查连续配乐时请同时监听 A3、A4。 |
| [rc.15](docs/changes/rc15.md) | 按解码采样数核对 AAC 时长，复查媒体池导入结果。自动选择的音效无法使用时尝试安全替补，并记录替补或跳过的原因。 |

## 能做什么

- **剪辑**　结合剧本、语音和画面证据选择对白及表演片段，保留同期声，标记需要复核的镜头。
- **字幕与片尾**　对齐字词时码，按剧本校正台词，结合语义和模板宽度断句。可在已有时间线上独立处理字幕与尾帧。
- **音乐与音效**　按剧情选择乐段和音效，控制对白与配乐的相对音量，局部处理突出的峰值。支持关联本地素材、导入分类记录和管理虚拟素材库。
- **工程交付**　通过 Resolve 本地脚本接口写入原生剪辑、音轨和标记，支持任务记录、复核与恢复。

## 从源码开始

只查看和调试界面时，安装 Node.js 和 npm 后，在仓库根目录执行以下命令。浏览器预览使用模拟数据，不需要模型或 Resolve。

```powershell
cd frontend
npm ci
npm run dev
```

在 `frontend` 目录中执行以下命令可检查 TypeScript 并构建桌面界面。生成的 `ui_dist/` 位于仓库根目录。

```powershell
npm run typecheck
npm run build
```

使用 Python 3.12 在仓库根目录运行一组离线测试。

```powershell
python -B -X utf8 -m unittest discover -s tests -p "test_episode_bin.py"
```

## 运行范围

仓库提供源码、测试、构建脚本、配置和校验清单。克隆后可独立开发前端和测试剪辑逻辑。运行完整桌面流程还需准备 [运行组件与授权素材](docs/RUNTIME.md)。完整包使用说明中的启动器、预装组件和随包媒体不包含在 Git 中。

6 个模型权重合计约 26.15 GiB。下载页提供固定版本链接、相对路径、字节数和 SHA-256。默认使用本地模型。选用在线服务时，请在自己的工作台中填写密钥，勿提交 `数据/` 目录、个人设置、日志或任务文件。

## 源码导览

| 目录或文件 | 用途 |
| --- | --- |
| `界面.py`、`edit_job.py` | 桌面宿主与任务入口，打包时宿主文件名为 `edit_ui.py` |
| `engine/` | 剪辑决策、音频、字幕、模型调用、素材库和 Resolve 写入 |
| `subtitle_kit/app/` | 字幕工具与基础预设 |
| `frontend/` | React、TypeScript 和 Vite 界面 |
| `launcher/` | Windows 启动器源码与图标 |
| `benchmarks/` | 构建、组件核验和完整包检查 |
| `tests/`、`engine/tests/`、`frontend/tests/` | 测试与模拟数据 |

第三方组件保留各自的许可与来源记录，见 [Liquid Glass](frontend/src/components/liquid-glass/UPSTREAM.json)、[jieba](engine/subtitle_language/NOTICE.md) 和 [组件清单](docs/components/)。
