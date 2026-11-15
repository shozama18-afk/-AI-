# prototype_RLA

空戦AIチャレンジの Youth 部門向け HandyRL/CUDA設定を、エージェント単位で管理する学習プロジェクトです。
初号機は `RLAagent_0/` です。

## 構成

- `RLAagent_0/` — 評価・推論用の提出パッケージ
- `training_config.yaml` — Ray、HandyRL、対戦生成、NN、学習器の統合設定
- `configs/` — Open/Youth、S/M方式、Factory、報酬のシミュレータ設定
- `MyReward.py` / `reward_config.json` — 自作報酬とそのパラメータ
- `setup_workspace.py` — 同梱 HandyRL から学習ワークスペースを生成

## セットアップ

リポジトリのルートで実行します。

```powershell
python Agents/prototype_RLA/setup_workspace.py
cd Agents/prototype_RLA/workspace
python main.py training_config.yaml --train
```

現在の短期試行は `Agents/BenchMark` を固定対戦相手に約100エピソード実行します。
学習済み重みは `workspace/results/Youth/Single/<日時>/policies/checkpoints/` に保存されます。
`Learner-latest.pth` を `RLAagent_0/` に置くと、次のコマンドで評価できます。

```powershell
python validate.py --myagent-module-path Agents/prototype_RLA/RLAagent_0 --num-validation 3
```

`training_config.yaml` 内の `policy_config.Learner.model_config` と
`RLAagent_0/model_config.yaml` は常に一致させてください。
