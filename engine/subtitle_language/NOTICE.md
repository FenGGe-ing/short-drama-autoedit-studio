# 字幕词性词典

`jieba-0.42.1.dict.gz` 包含 Jieba 0.42.1 源码包中未经改写的 `jieba/dict.txt`。词条包含词语、词频和词性。授权文字随包置于 `jieba-LICENSE.txt`。[Jieba 0.42.1 源码包](https://pypi.org/project/jieba/0.42.1/#files) · [上游授权](https://github.com/fxsjy/jieba/blob/master/LICENSE)

- 源码包 SHA-256 `055ca12f62674fafed09427f176506079bc135638a14e23e25be909131928db2`
- 解压的词典 SHA-256 `7197c3211ddd98962b036cdf40324d1ea2bfaa12bd028e68faa70111a88e12a8`

分句、字形折算、剧本发音校对和波形阈值取自 Resolve Short Drama Kit 0.1.11 的 `core/linebreak_engine.py`、`core/script_parser.py` 和 `engines/subtitle_waveform_tool.py`。此处保留离线逻辑，并允许调用方锁定只有一个源时码的多个字之间的断点。
