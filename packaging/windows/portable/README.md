# Windows WebUI 整合包

将整包解压到本机可写目录，双击 **启动配音.cmd**。页面会在默认浏览器打开，只监听本机。输入文字即可试听。参考录音可选，上传 WAV 后留空原文会在本机自动转写。关闭命令行窗口会停止服务。

| 版本 | 首次启动 | 以后启动 |
| --- | --- | --- |
| 离线完整版 | 直接使用包内的 Drama 3 Q4_K 和 SenseVoiceSmall | 无需联网 |
| 分离版 | 内置 SenseVoiceSmall，缺少 Q4_K 时自动下载 | 复用本地模型 |

已有对应版本的 GGUF 时，放在 `models/drama3-Q4_K.gguf`。分离版下载中断后，再次双击即可续传。下载器在 SHA-256 校验通过后才会写入正式文件名。请使用支持硬链接的本地 NTFS 目录下载。

双源下载包默认使用魔搭。首次下载时，启动器同时从魔搭和 Hugging Face 匿名试读同一段权重，Hugging Face 更快时会优先使用它。下载中断会尝试从另一站点接着下载。已有模型和离线版均跳过测速，无需登录或配置令牌。

两个版本都面向 Windows x64。显卡推理需要 NVIDIA 显卡和兼容 CUDA 13 的驱动。仅包含通用基座，无角色录音或适配器。默认自动规划显存，单路常驻，批量任务按余量临时增加会话，转写按需在 CPU 加载。可在「推理设置」选固定并行数或 CPU，也可用 `启动配音.cmd --cpu` 启动。

## 检查更新

双击 **检查更新.cmd** 即可手动查询。确认安装时输入 `Y`。新版放在原目录旁边，启动时双击新版的 **启动配音.cmd** 即可。正常启动不查询更新，不需要登录。

- 从魔搭和 GitHub Release 查询签名清单。两站版本不同时，只从提供较新有效清单的站点下载。两站清单一致时优先走魔搭，网络中断后可从 GitHub 续传。只有一个站点可用也能更新。
- 更新只下载包含程序和转写模型的分离版。已有 Q4_K 通过校验后以 NTFS 硬链接复用，旧版目录保留。需要回退时关闭新版并启动旧版即可。
- 若检查更新时提示无法验证或版本冲突，稍后再试。手动安装请完整解压到新目录，避免覆盖已有程序。

## Building local candidates

Use the release native products built with static MinGW runtimes, their audited notices, Python 3.10+, GNU objdump and Windows PowerShell. Populate `cache` with the files from [runtime.lock.json](../runtime.lock.json) except the GCC archive, plus [extra.lock.json](extra.lock.json). Use the filename from the URL unless a `file` field is supplied. The builder installs these private runtimes from the cache and needs no network.

Put the pinned [GGUF](https://huggingface.co/dat218/faster-drama3-GGUF/tree/0f31f7a20aa51bfa7c1fc16432972ef7998f8bb6), its LICENSE and its Notice under `weights`. Put [model.int8.onnx and tokens.txt](https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/tree/2365baeacb507f821a0c8120fcee3d484dba7a07) under `asr`. Keep all model files and build products outside the Git worktree.

```powershell
$inputs = @('--native', '../native', '--notices', '../notices', '--cache', '../cache',
            '--terms', '../weights', '--asr', '../asr')
python packaging/windows/build_webui.py @inputs --q4 ../weights/drama3-Q4_K.gguf --output ../offline.zip
python packaging/windows/build_webui.py @inputs --output ../download.zip
```

For a dual-source build, supply `--modelscope OWNER/REPO --revision COMMIT` for the published ModelScope copy. The launcher races anonymous reads of the first MiB, validates the range and sample SHA-256, and favors ModelScope on a close finish (150 ms) or an inconclusive probe (6 s). A transport failure can switch sources once. Both sources share a partial file and the same pinned full-file digest. A local write error or failed final integrity check stops the download. Builds with only the original Hugging Face configuration still work.

## Acceptance

Extract to a fresh directory and close any running instance from that directory. Use a machine with enough free GPU memory. The first smoke check runs the shipped launcher with a clean user profile, system-only PATH and invalid HTTP proxies. The second uses temporary NTFS hard links and installs a test-only audit hook in both the launcher and server. It rejects outgoing Python connections and checks the requested browser address without opening a tab. Check the browser launch by double-clicking the command file on a disconnected machine before public distribution.

```powershell
python -B tests/portable_webui.py
python -B packaging/windows/smoke_webui.py ../extracted
python -B packaging/windows/smoke_webui.py ../extracted --audit
```

These checks use real warmup, WAV, ASR, reference-conditioned synthesis, PCM and repeated default voice requests. By default the test never fetches weights. To test first-run acquisition, extract a separate download edition and run `python -B packaging/windows/smoke_webui.py ../download-test --download-direct`. This opts into a real download or resume and clears application proxies for the test processes. Check the host routing separately if a system VPN is in use.

The launcher owns one local server. A second launch reopens the same address. Ctrl+C closes the owner pipe to let the server shut down. If the child is still stuck after 15 seconds, the launcher terminates only that child. On Windows this also bounds a possible wait during native library teardown.

## Update channel

The client checks `fd3-webui-update.json` on the [Windows mirror](https://modelscope.cn/models/Creeper5261/faster-drama3-WebUI) and the latest stable [GitHub release](https://github.com/Creeper5261/faster-drama3/releases/latest). A regular CLI release without the Windows ZIP and signed manifest does not offer a WebUI upgrade. Each version must identify exactly one download ZIP.

Release the tested `FD3-WebUI-Windows-Download.zip` to the stable GitHub tag `vX.Y.Z` and copy the identical asset to the mirror. Upload the matching signed manifest to each channel after the ZIP is available. The installed client's public key authenticates the manifest. The signed fields are `product` (`faster-drama3-webui-windows-x64-v1`), `version` (`X.Y.Z`), `size` (bytes) and `sha256` (lowercase hex). The `signature` field contains an Ed25519 signature in hex over the other four fields serialized with Python's `json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("ascii")`. Never place signing credentials in the build directory. The original installer and its embedded public key must come from a trusted source.

Run `tests/webui_update.py` with the ZIP's embedded Python on Windows to exercise the shipped OpenSSL library, including rejection of tampered manifests and a mismatched key.

## Distribution

Built with Fish Audio. The [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE) governs the model. Include the original agreement, Notice and changes. Review the user terms required by section IV(b) before external distribution. SenseVoiceSmall is by Alibaba Group's FunAudioLLM / FunASR team. See the [model terms](https://github.com/QwenAudio/SenseVoice/blob/main/MODEL_LICENSE.md) and [third-party notices](notices.txt). Review the [CUDA redistribution terms](https://docs.nvidia.com/cuda/eula/) and applicable library source and relinking obligations for each release. Building a local ZIP does not publish it.
