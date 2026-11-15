# RLAagent_0

正規化した戦況観測を HandyRL のニューラルネットワークへ入力する、S方式の初号機です。

- `agent.py` — 観測生成、マスク、行動展開、飛行制御
- `agent_config.json` — 観測次元、正規化、行動候補、安全制限
- `model_config.yaml` — Actor/Critic、Set Transformer、LSTM設定
- `args.json` — 推論時の重みファイル
- `r8_sample_py/` — `setup_workspace.py` が生成する純Python NN実装

重みがない状態では未学習のランダム初期値で動作します。
