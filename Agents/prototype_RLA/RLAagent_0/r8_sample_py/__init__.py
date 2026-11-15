"""r8_contest_sample の純Pythonクラスだけを取り出したパッケージ。

tutorial/setup_workspace.py が
simulator/sample/modules/r8_contest_sample/r8_contest_sample/
からコピーして生成する。直接編集しても再実行すると上書きされる。

本来のパッケージ r8_contest_sample は __init__.py で C++ 拡張を読み込むため
ビルドが必要になるが、ここに置いたファイルはいずれも
ASRCAISim1.core / BasicAgentUtility / torch / gymnasium にしか依存しないため、
ビルドなしで利用できる。
"""
