# 第三方组件

- 本项目基于 [Applio 3.7.2](https://github.com/IAHispano/Applio/tree/3.7.2)。附带 [MIT 许可及版权声明](overlay/Applio/LICENSE) 和 [使用条款](overlay/Applio/TERMS_OF_USE.md)。修改了启动器、导航、训练、模型管理、推理与配音界面，新增卡片、自动翻唱与交付工具。原作者未对本项目作出背书。
- Windows 运行环境从上游下载，含 [FFmpeg](https://ffmpeg.org/legal.html)。具体二进制许可取决于构建选项。本仓库不镜像运行环境、分离权重和第三方 Python 安装包。下载来源和文件校验值见 manifest.json。分离使用 [audio-separator](https://github.com/nomadkaraoke/python-audio-separator) 和 UVR 系列模型，权重需按各自的许可使用。
- 可选粤语引擎 [CosyVoice](https://github.com/QwenAudio/CosyVoice) 及 [Fun-CosyVoice3](https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512) 标注 Apache-2.0。另行分发时需要保留适用的署名、许可和变更说明。
- 可选普通话引擎 [IndexTTS-2](https://github.com/index-tts/index-tts/blob/main/LICENSE_ZH.txt) 采用独立许可。安装前请阅读其授权条件、下游用户要求和限制。本包不附带其代码和权重。
- 请在分享作品前确认对录音、歌曲和声音拥有相应权利，并按适用要求标识合成内容。
