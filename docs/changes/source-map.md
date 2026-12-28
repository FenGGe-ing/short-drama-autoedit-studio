# rc.15–20 逐版文件清单

每个增量包都可以覆盖 [rc.14 公测完整包的副本](../../使用说明.md)。按「更新文件」逐项核对字节数和 SHA-256。下表统计各版累计包，不将不同版本的文件数相加。最后一列是分发目录中 `增量清单.json` 本身的摘要。

| 版本 | 包内文件数 | 合计字节 | 其中 Python 文件 | 增量清单 SHA-256 |
| --- | ---: | ---: | ---: | --- |
| [rc.20](rc20.md) | 71 | 6,590,996 | 62 | `2995524cafd7f6415a515cec0f325b8a391c88b369636dbbd4d1e3e31e927ab0` |
| [rc.19](rc19.md) | 43 | 5,835,245 | 36 | `c3fa7f7bcbcce6c3afd40784d56fc5eed315aedf00828f34f35d8fcc70b9b18f` |
| [rc.18](rc18.md) | 32 | 5,513,922 | 25 | `580561177087ec0278e080b45ecdbfeefc126adb18fddc35d052ace557da457a` |
| [rc.17](rc17.md) | 22 | 5,286,839 | 15 | `1ca2f81af224317cb50f33a3155b3b0ce6c22f78c01a1b8cb169f0dd41b43aa8` |
| [rc.16](rc16.md) | 19 | 5,221,891 | 12 | `8b51b5c4bfccdd69f0aa31db7b1671398d22b33c8048b673b27925f12e7ac55e` |
| [rc.15](rc15.md) | 16 | 5,163,743 | 9 | `8d0f250c484900b17e62282c284e3ef9daf710d96f5f3ac8461dbff8aa23001d` |

[基准完整清单](../../benchmarks/baselines/v0.4.1-rc.14.json)的 SHA-256 为 `6ef0ea4c4ae9db729097819bd34d8b84a5a8ca3a0ef85401e9b56c493451f1ca`。每次更新同时生成面向用户的使用说明、公测先读、启动器、前端产物以及主要和完整文件校验清单。rc.20 还生成 Windows 窗口合成组件。仓库保留对应源码和构建方法，省略编译产物。

## 从运行文件找到源代码

增量中的 `edit_ui.py` 对应 [界面.py](../../界面.py)，`runtime/portable_check.py` 对应 [benchmarks/public_check.py](../../benchmarks/public_check.py)。其余 Python 文件按包内路径存放。rc.17、rc.18、rc.19、rc.20 各次源码提交中的这些文件均与对应累计包逐项核对过。rc.15 和 rc.16 随 rc.17 合并提交，表中保留当时的增量清单摘要。

下方每版只列**相对上一个交付版本有变化**的 Python 文件，按源码所在目录分组。文件链接打开仓库当前实现。需要核对某版当时的内容、测试和前端差异时，请使用[各版源码对照](../../CHANGELOG.md)。

### [rc.20](rc20.md)

- 根目录　[`edit_job.py`](../../edit_job.py) · [`界面.py`](../../界面.py)
- `engine/`　[`bundled_readiness.py`](../../engine/bundled_readiness.py) · [`library_selection.py`](../../engine/library_selection.py) · [`local_evidence.py`](../../engine/local_evidence.py) · [`local_inference.py`](../../engine/local_inference.py) · [`model_policy.py`](../../engine/model_policy.py) · [`music_features.py`](../../engine/music_features.py) · [`music_match.py`](../../engine/music_match.py) · [`music_vocal.py`](../../engine/music_vocal.py) · [`planner.py`](../../engine/planner.py) · [`reaction_cache.py`](../../engine/reaction_cache.py) · [`run_job.py`](../../engine/run_job.py) · [`score_speech.py`](../../engine/score_speech.py) · [`score_timeline.py`](../../engine/score_timeline.py) · [`score_workspace.py`](../../engine/score_workspace.py) · [`score_workspace_worker.py`](../../engine/score_workspace_worker.py) · [`story_edit.py`](../../engine/story_edit.py) · [`subtitle_timeline.py`](../../engine/subtitle_timeline.py) · [`subtitle_workspace.py`](../../engine/subtitle_workspace.py) · [`subtitle_workspace_worker.py`](../../engine/subtitle_workspace_worker.py) · [`timeline_catalog.py`](../../engine/timeline_catalog.py) · [`virtual_library.py`](../../engine/virtual_library.py) · [`virtual_library_scan.py`](../../engine/virtual_library_scan.py) · [`visual_review.py`](../../engine/visual_review.py) · [`webview2_runtime.py`](../../engine/webview2_runtime.py) · [`workbench_check.py`](../../engine/workbench_check.py)
- `engine/subtitle_language/`　[`linebreak_engine.py`](../../engine/subtitle_language/linebreak_engine.py) · [`script_display.py`](../../engine/subtitle_language/script_display.py)
- `subtitle_kit/app/resolve_kit/`　[`service.py`](../../subtitle_kit/app/resolve_kit/service.py)
- `subtitle_kit/app/resolve_kit/core/`　[`linebreak_engine.py`](../../subtitle_kit/app/resolve_kit/core/linebreak_engine.py) · [`phrase_timing.py`](../../subtitle_kit/app/resolve_kit/core/phrase_timing.py) · [`pipeline_subtitles.py`](../../subtitle_kit/app/resolve_kit/core/pipeline_subtitles.py) · [`recognition_cache.py`](../../subtitle_kit/app/resolve_kit/core/recognition_cache.py) · [`reference_context.py`](../../subtitle_kit/app/resolve_kit/core/reference_context.py) · [`script_parser.py`](../../subtitle_kit/app/resolve_kit/core/script_parser.py)
- `subtitle_kit/app/resolve_kit/engines/`　[`asr_verify_tool.py`](../../subtitle_kit/app/resolve_kit/engines/asr_verify_tool.py) · [`subtitle_waveform_tool.py`](../../subtitle_kit/app/resolve_kit/engines/subtitle_waveform_tool.py)

### [rc.19](rc19.md)

- 根目录　[`界面.py`](../../界面.py)
- `subtitle_kit/app/resolve_kit/`　[`service.py`](../../subtitle_kit/app/resolve_kit/service.py)
- `subtitle_kit/app/resolve_kit/core/`　[`linebreak_engine.py`](../../subtitle_kit/app/resolve_kit/core/linebreak_engine.py) · [`phrase_display.py`](../../subtitle_kit/app/resolve_kit/core/phrase_display.py) · [`phrase_timing.py`](../../subtitle_kit/app/resolve_kit/core/phrase_timing.py) · [`pipeline_subtitles.py`](../../subtitle_kit/app/resolve_kit/core/pipeline_subtitles.py) · [`reference_context.py`](../../subtitle_kit/app/resolve_kit/core/reference_context.py) · [`script_parser.py`](../../subtitle_kit/app/resolve_kit/core/script_parser.py) · [`spoken_prefix.py`](../../subtitle_kit/app/resolve_kit/core/spoken_prefix.py) · [`supplement_audio.py`](../../subtitle_kit/app/resolve_kit/core/supplement_audio.py) · [`supplement_match.py`](../../subtitle_kit/app/resolve_kit/core/supplement_match.py) · [`supplement_windows.py`](../../subtitle_kit/app/resolve_kit/core/supplement_windows.py)

### [rc.18](rc18.md)

- 根目录　[`界面.py`](../../界面.py)
- `engine/`　[`append_project.py`](../../engine/append_project.py) · [`audio_mix_preview.py`](../../engine/audio_mix_preview.py) · [`music_envelope.py`](../../engine/music_envelope.py) · [`music_history.py`](../../engine/music_history.py) · [`native_export.py`](../../engine/native_export.py) · [`original_score.py`](../../engine/original_score.py) · [`run_job.py`](../../engine/run_job.py) · [`score_keyframes.py`](../../engine/score_keyframes.py) · [`score_workspace_worker.py`](../../engine/score_workspace_worker.py)
- `engine/native/`　[`clips.py`](../../engine/native/clips.py) · [`state.py`](../../engine/native/state.py) · [`timeline.py`](../../engine/native/timeline.py) · [`volume_draft.py`](../../engine/native/volume_draft.py) · [`volume_keys.py`](../../engine/native/volume_keys.py)

### [rc.17](rc17.md)

- 根目录　[`界面.py`](../../界面.py)
- `engine/`　[`local_evidence.py`](../../engine/local_evidence.py) · [`local_inference.py`](../../engine/local_inference.py) · [`model_policy.py`](../../engine/model_policy.py)

### [rc.16](rc16.md)

- 根目录　[`界面.py`](../../界面.py)
- `engine/`　[`cut_decisions.py`](../../engine/cut_decisions.py) · [`music_balance.py`](../../engine/music_balance.py) · [`music_dialogue.py`](../../engine/music_dialogue.py) · [`score_workspace_worker.py`](../../engine/score_workspace_worker.py)

### [rc.15](rc15.md)

- 根目录　[`界面.py`](../../界面.py)
- `benchmarks/`　[`public_check.py`](../../benchmarks/public_check.py)
- `engine/`　[`editorial_audio.py`](../../engine/editorial_audio.py) · [`run_job.py`](../../engine/run_job.py) · [`score_bins.py`](../../engine/score_bins.py) · [`score_workspace_worker.py`](../../engine/score_workspace_worker.py)
- `engine/native/`　[`clips.py`](../../engine/native/clips.py) · [`effect_import.py`](../../engine/native/effect_import.py) · [`timeline.py`](../../engine/native/timeline.py)

## 前端与打包

- 每版同步 [npm 版本](../../frontend/package.json)、[锁文件](../../frontend/package-lock.json)和 [Windows 启动器](../../launcher/WindowsLauncher.cs)。rc.18、rc.19 已生成的主脚本与上版仅版本字样不同。rc.20 还更新界面、样式入口和跨页任务状态。
- rc.15 调整[累计构建](../../benchmarks/build_release.py)和[差异比较](../../benchmarks/portable_delta.py)。rc.20 的[便携版](../../benchmarks/build_portable.py)、[公测版](../../benchmarks/build_public.py)和累计包都从宿主源码[构建合成桥](../../benchmarks/wuc_build.py)。
- [前端回归](../../frontend/tests/)与 [Python 回归](../../tests/)使用独立样例。私有工程、媒体、个人设置、审片和验收数据均不在仓库内。

[返回更新记录](../../CHANGELOG.md)
